/**
 * Cloudflare Worker router & proxy for EchoRAG.
 * - Serves frontend static assets from ./frontend/dist
 * - Proxies /query, /health, /config, /warmup, /stats, and /api to backend
 * - Injects CORS headers on all API responses
 */
export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    // Handle CORS preflight requests
    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type, Authorization",
          "Access-Control-Max-Age": "86400",
        },
      });
    }

    // Target Python backend URL (Render, Railway, or VPS)
    const backendUrl = env.BACKEND_URL || "https://echorag-backend.onrender.com";

    // Detect API routes
    const apiPrefixes = ["/query", "/health", "/config", "/warmup", "/stats", "/api"];
    const isApi = apiPrefixes.some((prefix) => url.pathname.startsWith(prefix));

    if (isApi) {
      const target = new URL(url.pathname + url.search, backendUrl);
      const forwardReq = new Request(target, {
        method: request.method,
        headers: request.headers,
        body: request.body,
        redirect: "follow",
      });

      try {
        const response = await fetch(forwardReq);
        const headers = new Headers(response.headers);
        headers.set("Access-Control-Allow-Origin", "*");
        headers.set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
        headers.set("Access-Control-Allow-Headers", "Content-Type, Authorization");
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      } catch (err) {
        return new Response(
          JSON.stringify({
            error: "Backend service temporarily unavailable",
            details: err.message,
            target: target.toString(),
          }),
          {
            status: 502,
            headers: {
              "Content-Type": "application/json",
              "Access-Control-Allow-Origin": "*",
            },
          }
        );
      }
    }

    // Serve static assets if configured
    if (env.ASSETS) {
      return env.ASSETS.fetch(request);
    }

    return new Response("Not found", { status: 404 });
  },
};
