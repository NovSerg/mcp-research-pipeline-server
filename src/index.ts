#!/usr/bin/env node

import express, { Request, Response } from "express";
import cors from "cors";
import { randomUUID } from "node:crypto";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { isInitializeRequest } from "@modelcontextprotocol/sdk/types.js";
import fetch from "node-fetch";
import { z } from "zod";
import dotenv from "dotenv";
import * as fs from "fs/promises";
import * as path from "path";

// Load environment variables
dotenv.config();

// API configuration
const OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY || "";
const SERPAPI_KEY = process.env.SERPAPI_KEY || "";

// Data directory for saving reports
const DATA_DIR = path.join(process.cwd(), "data", "reports");

// Ensure data directory exists
async function ensureDataDir() {
  try {
    await fs.mkdir(DATA_DIR, { recursive: true });
  } catch (error) {
    // Directory already exists
  }
}

// ========== SEARCH WEB TOOL ==========

interface SearchResult {
  title: string;
  link: string;
  snippet: string;
}

interface SerpApiResponse {
  organic_results?: Array<{
    title: string;
    link: string;
    snippet: string;
  }>;
  error?: string;
}

interface DuckDuckGoResponse {
  RelatedTopics?: Array<{
    Text?: string;
    FirstURL?: string;
  }>;
  AbstractText?: string;
  AbstractURL?: string;
}

async function searchWeb(query: string, maxResults: number = 5): Promise<SearchResult[]> {
  // Try SerpAPI first if key is available
  if (SERPAPI_KEY) {
    try {
      const url = `https://serpapi.com/search.json?q=${encodeURIComponent(query)}&api_key=${SERPAPI_KEY}&num=${maxResults}`;
      const response = await fetch(url);
      const data = (await response.json()) as SerpApiResponse;

      if (data.organic_results) {
        return data.organic_results.slice(0, maxResults).map(result => ({
          title: result.title,
          link: result.link,
          snippet: result.snippet,
        }));
      }
    } catch (error) {
      console.error("[Search] SerpAPI error:", error);
    }
  }

  // Fallback to DuckDuckGo instant answer API
  try {
    const url = `https://api.duckduckgo.com/?q=${encodeURIComponent(query)}&format=json&no_html=1&skip_disambig=1`;
    const response = await fetch(url);
    const data = (await response.json()) as DuckDuckGoResponse;

    const results: SearchResult[] = [];

    // Add abstract if available
    if (data.AbstractText && data.AbstractURL) {
      results.push({
        title: "Summary",
        link: data.AbstractURL,
        snippet: data.AbstractText,
      });
    }

    // Add related topics
    if (data.RelatedTopics) {
      for (const topic of data.RelatedTopics.slice(0, maxResults - results.length)) {
        if (topic.Text && topic.FirstURL) {
          results.push({
            title: topic.Text.split(" - ")[0] || topic.Text.slice(0, 50),
            link: topic.FirstURL,
            snippet: topic.Text,
          });
        }
      }
    }

    return results;
  } catch (error) {
    console.error("[Search] DuckDuckGo error:", error);
    throw new Error(`Failed to search: ${error}`);
  }
}

// ========== SUMMARIZE CONTENT TOOL ==========

interface OpenRouterResponse {
  choices?: Array<{
    message?: {
      content?: string;
    };
  }>;
  error?: {
    message?: string;
  };
}

async function summarizeContent(
  content: string,
  style: "brief" | "detailed" | "bullet_points" = "brief",
  language: string = "ru"
): Promise<string> {
  if (!OPENROUTER_API_KEY) {
    // Fallback: simple text truncation with basic summary
    const words = content.split(/\s+/);
    if (words.length <= 100) {
      return content;
    }
    return `[Auto-summary] ${words.slice(0, 100).join(" ")}...`;
  }

  const stylePrompts: Record<string, string> = {
    brief: "Provide a brief summary in 2-3 sentences.",
    detailed: "Provide a detailed summary covering all main points.",
    bullet_points: "Summarize the main points as a bullet list.",
  };

  const languagePrompts: Record<string, string> = {
    ru: "Respond in Russian.",
    en: "Respond in English.",
  };

  const systemPrompt = `You are a summarization assistant. ${stylePrompts[style]} ${languagePrompts[language] || ""}`;

  try {
    const response = await fetch("https://openrouter.ai/api/v1/chat/completions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${OPENROUTER_API_KEY}`,
      },
      body: JSON.stringify({
        model: "openai/gpt-4o-mini",
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: `Summarize the following content:\n\n${content}` },
        ],
        max_tokens: 1000,
      }),
    });

    const data = (await response.json()) as OpenRouterResponse;

    if (data.error) {
      throw new Error(data.error.message || "OpenRouter API error");
    }

    return data.choices?.[0]?.message?.content || "Unable to generate summary";
  } catch (error) {
    console.error("[Summarize] Error:", error);
    throw new Error(`Failed to summarize: ${error}`);
  }
}

// ========== SAVE TO FILE TOOL ==========

async function saveToFile(
  content: string,
  filename: string,
  format: "markdown" | "json" | "text" = "markdown"
): Promise<string> {
  await ensureDataDir();

  // Sanitize filename
  const sanitizedFilename = filename.replace(/[^a-zA-Z0-9_\-]/g, "_");
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");

  let extension: string;
  let formattedContent: string;

  switch (format) {
    case "json":
      extension = ".json";
      formattedContent = JSON.stringify({ content, savedAt: new Date().toISOString() }, null, 2);
      break;
    case "text":
      extension = ".txt";
      formattedContent = content;
      break;
    case "markdown":
    default:
      extension = ".md";
      formattedContent = `# Research Report\n\n**Generated:** ${new Date().toLocaleString()}\n\n---\n\n${content}`;
      break;
  }

  const fullFilename = `${sanitizedFilename}_${timestamp}${extension}`;
  const filePath = path.join(DATA_DIR, fullFilename);

  await fs.writeFile(filePath, formattedContent, "utf-8");

  return filePath;
}

// ========== RESEARCH PIPELINE META-TOOL ==========

interface PipelineResult {
  query: string;
  searchResults: SearchResult[];
  summary: string;
  savedTo: string;
  executionTime: number;
}

async function runResearchPipeline(
  query: string,
  maxResults: number = 5,
  summaryStyle: "brief" | "detailed" | "bullet_points" = "bullet_points",
  language: string = "ru",
  filename?: string
): Promise<PipelineResult> {
  const startTime = Date.now();

  console.log(`[Pipeline] Starting research for: "${query}"`);

  // Step 1: Search
  console.log("[Pipeline] Step 1: Searching...");
  const searchResults = await searchWeb(query, maxResults);

  if (searchResults.length === 0) {
    throw new Error("No search results found");
  }

  // Step 2: Prepare content for summarization
  const contentToSummarize = searchResults
    .map((r, i) => `${i + 1}. ${r.title}\n${r.snippet}\nSource: ${r.link}`)
    .join("\n\n");

  // Step 3: Summarize
  console.log("[Pipeline] Step 2: Summarizing...");
  const summary = await summarizeContent(contentToSummarize, summaryStyle, language);

  // Step 4: Save to file
  console.log("[Pipeline] Step 3: Saving...");
  const reportContent = `## Query: ${query}\n\n### Summary\n\n${summary}\n\n### Sources\n\n${searchResults.map((r, i) => `${i + 1}. [${r.title}](${r.link})\n   ${r.snippet}`).join("\n\n")}`;

  const savedTo = await saveToFile(
    reportContent,
    filename || query.slice(0, 30).replace(/\s+/g, "_"),
    "markdown"
  );

  const executionTime = Date.now() - startTime;
  console.log(`[Pipeline] Completed in ${executionTime}ms`);

  return {
    query,
    searchResults,
    summary,
    savedTo,
    executionTime,
  };
}

// ========== MCP SERVER ==========

const createServer = () => {
  const server = new McpServer(
    {
      name: "mcp-research-pipeline-server",
      version: "1.0.0",
    },
    {
      capabilities: {
        tools: {},
      },
    }
  );

  // Tool 1: Search Web
  server.tool(
    "search_web",
    "Search the web for information on a given query. Returns titles, links, and snippets from search results.",
    {
      query: z.string().describe("Search query (e.g., 'AI trends 2025', 'TypeScript best practices')"),
      max_results: z
        .number()
        .min(1)
        .max(10)
        .default(5)
        .describe("Maximum number of results to return (1-10)"),
    },
    {
      title: "Web Search",
    },
    async ({ query, max_results = 5 }) => {
      const results = await searchWeb(query, max_results);
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(results, null, 2),
          },
        ],
      };
    }
  );

  // Tool 2: Summarize Content
  server.tool(
    "summarize_content",
    "Summarize text content using AI. Supports different styles: brief (2-3 sentences), detailed (full coverage), or bullet_points.",
    {
      content: z.string().describe("Text content to summarize"),
      style: z
        .enum(["brief", "detailed", "bullet_points"])
        .default("brief")
        .describe("Summary style: brief, detailed, or bullet_points"),
      language: z
        .string()
        .default("ru")
        .describe("Output language code (e.g., 'ru', 'en')"),
    },
    {
      title: "Summarize Content",
    },
    async ({ content, style = "brief", language = "ru" }) => {
      const summary = await summarizeContent(content, style, language);
      return {
        content: [
          {
            type: "text",
            text: summary,
          },
        ],
      };
    }
  );

  // Tool 3: Save to File
  server.tool(
    "save_to_file",
    "Save content to a file in the reports directory. Supports markdown, JSON, or plain text formats.",
    {
      content: z.string().describe("Content to save"),
      filename: z.string().describe("Base filename (without extension, will be sanitized)"),
      format: z
        .enum(["markdown", "json", "text"])
        .default("markdown")
        .describe("Output format: markdown, json, or text"),
    },
    {
      title: "Save to File",
    },
    async ({ content, filename, format = "markdown" }) => {
      const filePath = await saveToFile(content, filename, format);
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({
              success: true,
              filePath,
              message: `Content saved to ${filePath}`,
            }, null, 2),
          },
        ],
      };
    }
  );

  // Tool 4: Run Research Pipeline (Meta-tool)
  server.tool(
    "run_research_pipeline",
    "Execute a complete research pipeline: search web -> summarize results -> save report. This is a meta-tool that chains search_web, summarize_content, and save_to_file together.",
    {
      query: z.string().describe("Research query (e.g., 'Machine learning trends 2025')"),
      max_results: z
        .number()
        .min(1)
        .max(10)
        .default(5)
        .describe("Number of search results to process"),
      summary_style: z
        .enum(["brief", "detailed", "bullet_points"])
        .default("bullet_points")
        .describe("How to format the summary"),
      language: z
        .string()
        .default("ru")
        .describe("Output language for summary"),
      filename: z
        .string()
        .optional()
        .describe("Custom filename for the report (optional)"),
    },
    {
      title: "Research Pipeline",
    },
    async ({ query, max_results = 5, summary_style = "bullet_points", language = "ru", filename }) => {
      const result = await runResearchPipeline(query, max_results, summary_style, language, filename);
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({
              success: true,
              query: result.query,
              resultsFound: result.searchResults.length,
              summary: result.summary,
              savedTo: result.savedTo,
              executionTimeMs: result.executionTime,
            }, null, 2),
          },
        ],
      };
    }
  );

  // Tool 5: List Reports
  server.tool(
    "list_reports",
    "List all saved research reports in the reports directory.",
    {},
    {
      title: "List Reports",
    },
    async () => {
      await ensureDataDir();
      const files = await fs.readdir(DATA_DIR);
      const reports = files.filter(f => f.endsWith(".md") || f.endsWith(".json") || f.endsWith(".txt"));

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({
              directory: DATA_DIR,
              reports,
              count: reports.length,
            }, null, 2),
          },
        ],
      };
    }
  );

  return server;
};

// Server configuration
const MCP_PORT = process.env.MCP_RESEARCH_PORT ? parseInt(process.env.MCP_RESEARCH_PORT, 10) : 3003;

// Create Express app
const app = express();
app.use(express.json());

// Enable CORS
app.use(
  cors({
    origin: "*",
    exposedHeaders: ["Mcp-Session-Id"],
  })
);

// Map to store transports by session ID
const transports: Record<string, StreamableHTTPServerTransport> = {};

// Health check endpoint
app.get("/health", (_req, res) => {
  res.json({
    status: "ok",
    server: "mcp-research-pipeline-server",
    version: "1.0.0",
    apiKeysConfigured: {
      openrouter: !!OPENROUTER_API_KEY,
      serpapi: !!SERPAPI_KEY,
    },
  });
});

// MCP POST endpoint
app.post("/mcp", async (req: Request, res: Response) => {
  const sessionId = req.headers["mcp-session-id"] as string | undefined;

  try {
    let transport: StreamableHTTPServerTransport;

    if (sessionId && transports[sessionId]) {
      transport = transports[sessionId];
    } else if (!sessionId && isInitializeRequest(req.body)) {
      transport = new StreamableHTTPServerTransport({
        sessionIdGenerator: () => randomUUID(),
        onsessioninitialized: (sessionId) => {
          console.log(`[MCP] Session initialized: ${sessionId}`);
          transports[sessionId] = transport;
        },
      });

      transport.onclose = () => {
        const sid = transport.sessionId;
        if (sid && transports[sid]) {
          delete transports[sid];
        }
      };

      const server = createServer();
      await server.connect(transport);
      await transport.handleRequest(req, res, req.body);
      return;
    } else {
      res.status(400).json({
        jsonrpc: "2.0",
        error: {
          code: -32000,
          message: "Bad Request: No valid session ID provided",
        },
        id: null,
      });
      return;
    }

    await transport.handleRequest(req, res, req.body);
  } catch (error) {
    console.error("[MCP] Error:", error);
    if (!res.headersSent) {
      res.status(500).json({
        jsonrpc: "2.0",
        error: {
          code: -32603,
          message: "Internal server error",
        },
        id: null,
      });
    }
  }
});

// MCP GET endpoint (SSE)
app.get("/mcp", async (req: Request, res: Response) => {
  const sessionId = req.headers["mcp-session-id"] as string | undefined;

  if (!sessionId || !transports[sessionId]) {
    res.status(400).send("Invalid or missing session ID");
    return;
  }

  const transport = transports[sessionId];
  await transport.handleRequest(req, res);
});

// MCP DELETE endpoint
app.delete("/mcp", async (req: Request, res: Response) => {
  const sessionId = req.headers["mcp-session-id"] as string | undefined;

  if (!sessionId || !transports[sessionId]) {
    res.status(400).send("Invalid or missing session ID");
    return;
  }

  const transport = transports[sessionId];
  await transport.handleRequest(req, res);
});

// Start server
app.listen(MCP_PORT, () => {
  console.log(`\n${'='.repeat(60)}`);
  console.log(`🔬 MCP Research Pipeline Server`);
  console.log(`${'='.repeat(60)}`);
  console.log(`📡 Server URL: http://localhost:${MCP_PORT}`);
  console.log(`🏥 Health check: http://localhost:${MCP_PORT}/health`);
  console.log(`\n🔑 API Configuration:`);
  console.log(`   OpenRouter: ${OPENROUTER_API_KEY ? "✅ Configured" : "⚠️ Not configured (fallback mode)"}`);
  console.log(`   SerpAPI: ${SERPAPI_KEY ? "✅ Configured" : "⚠️ Not configured (using DuckDuckGo)"}`);
  console.log(`\n📋 Available tools:`);
  console.log(`   • search_web          - Search the web`);
  console.log(`   • summarize_content   - Summarize text with AI`);
  console.log(`   • save_to_file        - Save content to file`);
  console.log(`   • run_research_pipeline - Chain all tools`);
  console.log(`   • list_reports        - List saved reports`);
  console.log(`\n📁 Reports directory: ${DATA_DIR}`);
  console.log(`${'='.repeat(60)}\n`);
});

// Graceful shutdown
process.on("SIGINT", async () => {
  console.log("\n[MCP] Shutting down...");
  for (const sessionId in transports) {
    try {
      await transports[sessionId].close();
      delete transports[sessionId];
    } catch (error) {
      console.error(`[MCP] Error closing session ${sessionId}:`, error);
    }
  }
  process.exit(0);
});
