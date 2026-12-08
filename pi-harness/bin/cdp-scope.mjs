#!/usr/bin/env node
/**
 * cdp-scope: a CDP endpoint that shows one browser context of a shared Chromium, for one episode's Playwright MCP.
 *
 *   node cdp-scope.mjs --upstream http://127.0.0.1:<cdp port> --context <browserContextId> [--allow-dir DIR]...
 *   prints {"port": N} on stdout once it listens on 127.0.0.1:N; `--cdp-endpoint http://127.0.0.1:N` connects to it.
 *
 * Why: the eval runs several episodes in one Chromium, each in its own browser context (the signed-in cookies, the
 * tab browser-recall records). Playwright's connectOverCDP puts every page of every context into its default context,
 * so Playwright MCP would list (and could drive) the other episodes' tabs. Through this endpoint it sees only the
 * episode's own context: targets of other contexts are never attached or announced, and new tabs open in the
 * episode's context (so they carry its cookies). The tool itself is unchanged.
 *
 * Also refused (the browser runs as root; the MCP process does not): navigating to a URL that is not http(s), about,
 * data or blob (file://, chrome://, ...); a file upload (DOM.setFileInputFiles) or download path outside --allow-dir;
 * closing the browser; reaching other contexts' targets or the browser target.
 */
import { createServer } from "node:http";
import { realpathSync } from "node:fs";
import { resolve, sep } from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { WebSocket, WebSocketServer } = require("ws");

const argv = process.argv.slice(2);
const opt = (name) => argv.flatMap((a, i) => (a === name ? [argv[i + 1]] : []));
const upstream = opt("--upstream")[0];
const ctx = opt("--context")[0];
const allowDirs = opt("--allow-dir").map((d) => realpathSync(d));
if (!upstream || !ctx) {
	console.error("usage: cdp-scope.mjs --upstream http://127.0.0.1:PORT --context ID [--allow-dir DIR]...");
	process.exit(2);
}

const NAV_OK = /^(https?:|about:|data:|blob:)/i;
const BLOCKED = new Set(["Browser.close", "Browser.crash", "Browser.crashGpuProcess", "Target.attachToBrowserTarget",
	"Target.exposeDevToolsProtocol", "Target.disposeBrowserContext"]);
const INTERNAL = 2_000_000_000;

function inAllowed(p) {
	let real;
	try {
		real = realpathSync(resolve(p));
	} catch {
		return false;
	}
	return allowDirs.some((d) => real === d || real.startsWith(d.endsWith(sep) ? d : d + sep));
}

async function browserWsUrl() {
	const r = await fetch(`${upstream}/json/version`);
	return (await r.json()).webSocketDebuggerUrl;
}

const server = createServer(async (req, res) => {
	if (/^\/json\/version\/?$/.test(req.url ?? "")) {
		try {
			const r = await fetch(`${upstream}/json/version`);
			const v = await r.json();
			v.webSocketDebuggerUrl = `ws://127.0.0.1:${server.address().port}/devtools/browser/scoped`;
			res.writeHead(200, { "content-type": "application/json" });
			res.end(JSON.stringify(v));
		} catch (e) {
			res.writeHead(502);
			res.end(String(e));
		}
		return;
	}
	res.writeHead(404);
	res.end();
});

const wss = new WebSocketServer({ noServer: true, maxPayload: 256 * 1024 * 1024 });
server.on("upgrade", (req, socket, head) => wss.handleUpgrade(req, socket, head, (ws) => bridge(ws)));

async function bridge(client) {
	const up = new WebSocket(await browserWsUrl(), { perMessageDeflate: false, maxPayload: 256 * 1024 * 1024 });
	const queue = [];
	const ours = new Set(); // target ids of the episode's context
	const allowed = new Set(); // session ids of attached targets the client may use
	const blocked = new Set(); // session ids attached by auto-attach in other contexts (released, never shown)
	const pending = new Map(); // `${sessionId}:${id}` -> method, for responses that need filtering
	let internal = INTERNAL;
	const toUp = (m) => (up.readyState === WebSocket.OPEN ? up.send(JSON.stringify(m)) : queue.push(JSON.stringify(m)));
	const toClient = (m) => client.readyState === WebSocket.OPEN && client.send(JSON.stringify(m));
	const refuse = (m, why) => toClient({ id: m.id, ...(m.sessionId ? { sessionId: m.sessionId } : {}), error: { code: -32000, message: `cdp-scope: ${why}` } });
	up.on("open", () => {
		for (const s of queue.splice(0)) up.send(s);
	});
	up.on("close", () => client.close());
	up.on("error", () => client.close());
	client.on("close", () => up.close());

	client.on("message", (data) => {
		let m;
		try {
			m = JSON.parse(data.toString());
		} catch {
			return;
		}
		const p = m.params ?? {};
		if (m.sessionId && blocked.has(m.sessionId)) return refuse(m, "no such session");
		if (BLOCKED.has(m.method)) return refuse(m, `${m.method} is not allowed`);
		if (m.method === "Target.createTarget") {
			if (p.browserContextId && p.browserContextId !== ctx) return refuse(m, "other browser contexts are not available");
			if (p.url && !NAV_OK.test(p.url)) return refuse(m, `navigation to ${p.url.split(":")[0]}: URLs is not allowed`);
			m.params = { ...p, browserContextId: ctx };
		}
		if (m.method === "Page.navigate" && !NAV_OK.test(p.url ?? "")) return refuse(m, `navigation to ${String(p.url).split(":")[0]}: URLs is not allowed`);
		if (["Target.attachToTarget", "Target.closeTarget", "Target.activateTarget", "Target.getTargetInfo"].includes(m.method)
			&& p.targetId && !ours.has(p.targetId)) return refuse(m, "no such target");
		if (m.method === "DOM.setFileInputFiles" && !(p.files ?? []).every(inAllowed)) return refuse(m, "file is outside the allowed folders");
		if (/^(Browser|Page)\.setDownloadBehavior$/.test(m.method) && p.downloadPath && !inAllowed(p.downloadPath))
			return refuse(m, "download path is outside the allowed folders");
		if (m.method === "Target.getTargets") pending.set(`${m.sessionId ?? ""}:${m.id}`, m.method);
		toUp(m);
	});

	up.on("message", (data) => {
		let m;
		try {
			m = JSON.parse(data.toString());
		} catch {
			return;
		}
		if (typeof m.id === "number" && m.id >= INTERNAL) return; // our own release/detach calls
		if (m.sessionId && blocked.has(m.sessionId)) return;
		if (m.id !== undefined) {
			const key = `${m.sessionId ?? ""}:${m.id}`;
			if (pending.get(key) === "Target.getTargets" && m.result?.targetInfos)
				m.result.targetInfos = m.result.targetInfos.filter((t) => t.browserContextId === ctx);
			pending.delete(key);
			return toClient(m);
		}
		const p = m.params ?? {};
		const ti = p.targetInfo;
		switch (m.method) {
			case "Target.attachedToTarget":
				if (m.sessionId) {
					// a child of a session the client already has (iframe, worker of the episode's page)
					allowed.add(p.sessionId);
					break;
				}
				if (ti?.browserContextId === ctx) {
					ours.add(ti.targetId);
					allowed.add(p.sessionId);
					break;
				}
				blocked.add(p.sessionId);
				if (p.waitingForDebugger) toUp({ id: internal++, sessionId: p.sessionId, method: "Runtime.runIfWaitingForDebugger" });
				toUp({ id: internal++, method: "Target.detachFromTarget", params: { sessionId: p.sessionId } });
				return;
			case "Target.detachedFromTarget":
				if (blocked.delete(p.sessionId)) return;
				allowed.delete(p.sessionId);
				break;
			case "Target.targetCreated":
			case "Target.targetInfoChanged":
				if (ti?.browserContextId !== ctx) return;
				ours.add(ti.targetId);
				break;
			case "Target.targetDestroyed":
			case "Target.targetCrashed":
				if (!ours.has(p.targetId)) return;
				if (m.method === "Target.targetDestroyed") ours.delete(p.targetId);
				break;
		}
		toClient(m);
	});
}

server.listen(0, "127.0.0.1", () => {
	process.stdout.write(JSON.stringify({ port: server.address().port }) + "\n");
});
process.stdin.on("end", () => process.exit(0)); // the harness closes stdin (or exits) when the episode ends
process.stdin.resume();
