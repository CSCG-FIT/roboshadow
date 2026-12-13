// Copyright 2026 PyRUA-Lean Contributors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0

/**
 * The arm's tools for the pi agent (`--runtime pi`, see `pyrualean/pi_runtime.py`).
 *
 * The extension lists the tools of PyRUA-Lean's in-process MCP server (`PYRUALEAN_MCP_URL`) and
 * registers each one with `pi.registerTool` under its own name (`python` or `run_program`, and
 * `finish`), with the server's description and input schema.  A call is forwarded to the server
 * through the MCP SDK; its text and image blocks come back as the tool result, `isError` as an
 * error result.  A recorded `finish` ends the run: pi makes no further model request.
 *
 * pi's own MCP client is not used: it would name the tools `mcp__pyrualean__*`, list the server
 * in the system prompt and turn on codemode, so the agent would not see the tools the other
 * runtimes give it.
 *
 * The requests go through `loopbackFetch` (node:http, no timeout) rather than the global fetch
 * pi installs, whose idle timeout (`httpIdleTimeoutMs`, 300 s) would cut a long cell short; the
 * MCP request timeout is the episode's budget (`PYRUALEAN_PI_TOOL_TIMEOUT_S`).
 */

import { request as httpRequest } from "node:http";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";

const URL_ENV = "PYRUALEAN_MCP_URL";
const TIMEOUT_ENV = "PYRUALEAN_PI_TOOL_TIMEOUT_S";
const DEFAULT_TIMEOUT_S = 7200;

type Block = { type: "text"; text: string } | { type: "image"; data: string; mimeType: string };

/** A fetch over node:http for the loopback MCP server: whole responses, no idle timeout. */
async function loopbackFetch(input: string | URL | Request, init?: RequestInit): Promise<Response> {
	const url = new URL(input instanceof Request ? input.url : String(input));
	if (url.protocol !== "http:") throw new Error(`pyrualean: not a loopback http URL: ${url}`);
	const headers: Record<string, string> = {};
	new Headers(init?.headers).forEach((value, key) => {
		headers[key] = value;
	});
	const body =
		init?.body == null
			? undefined
			: typeof init.body === "string"
				? Buffer.from(init.body)
				: Buffer.from(await new Response(init.body).arrayBuffer());
	return new Promise((resolve, reject) => {
		const req = httpRequest(
			url,
			{ method: init?.method ?? "GET", headers, agent: false, signal: init?.signal ?? undefined },
			(res) => {
				const chunks: Buffer[] = [];
				res.on("data", (chunk: Buffer) => chunks.push(chunk));
				res.on("error", reject);
				res.on("end", () => {
					const out = new Headers();
					for (const [key, value] of Object.entries(res.headers)) {
						for (const item of Array.isArray(value) ? value : value === undefined ? [] : [value]) {
							out.append(key, item);
						}
					}
					const status = res.statusCode ?? 502;
					const empty = status === 204 || status === 205 || status === 304;
					resolve(
						new Response(empty ? null : Buffer.concat(chunks), {
							status,
							statusText: res.statusMessage,
							headers: out,
						}),
					);
				});
			},
		);
		req.on("error", reject);
		req.end(body);
	});
}

/** MCP content blocks as pi content blocks (anything but text and images as its JSON). */
function toContent(content: unknown): Block[] {
	const blocks: Block[] = [];
	for (const block of Array.isArray(content) ? content : []) {
		if (block?.type === "text") {
			blocks.push({ type: "text", text: String(block.text ?? "") });
		} else if (block?.type === "image" && typeof block.data === "string") {
			blocks.push({ type: "image", data: block.data, mimeType: String(block.mimeType ?? "image/png") });
		} else {
			blocks.push({ type: "text", text: JSON.stringify(block) });
		}
	}
	return blocks.length > 0 ? blocks : [{ type: "text", text: "" }];
}

async function connect(url: string): Promise<Client> {
	const client = new Client({ name: "pyrualean-pi", version: "0.2.0" });
	await client.connect(new StreamableHTTPClientTransport(new URL(url), { fetch: loopbackFetch }));
	return client;
}

export default async function pyrualean(pi: ExtensionAPI): Promise<void> {
	const url = process.env[URL_ENV];
	if (!url) throw new Error(`pyrualean: ${URL_ENV} is not set`);
	const timeoutS = Number(process.env[TIMEOUT_ENV] || DEFAULT_TIMEOUT_S);
	const timeoutMs = Math.max(1, Math.ceil((Number.isFinite(timeoutS) ? timeoutS : DEFAULT_TIMEOUT_S) * 1000));
	// The server is stateless: one client for the listing and every call.
	const client = await connect(url);
	const { tools } = await client.listTools();
	for (const tool of tools) {
		const schema = (tool.inputSchema ?? {}) as Record<string, unknown>;
		pi.registerTool({
			name: tool.name,
			label: tool.name,
			description: tool.description ?? tool.name,
			parameters: { ...schema, type: "object", properties: schema.properties ?? {} } as never,
			// The robot is one shared state: never two calls at once.
			executionMode: "sequential",
			async execute(_toolCallId, params, signal) {
				const result = await client.callTool(
					{ name: tool.name, arguments: (params ?? {}) as Record<string, unknown> },
					undefined,
					{ signal, timeout: timeoutMs, maxTotalTimeout: timeoutMs },
				);
				const isError = Boolean(result.isError);
				return {
					content: toContent(result.content),
					details: { server: url, isError },
					...(isError ? { isError: true } : {}),
					// `finish` was recorded: the episode is over, no follow-up request.
					...(tool.name === "finish" && !isError ? { terminate: true } : {}),
				};
			},
		});
	}
}
