import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App.jsx";

describe("App query -> answer smoke flow (mocked transport)", () => {
  beforeEach(() => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      Response.json({
        status: "ok",
        llm_in_use: true,
        llm_provider: "gemini",
        max_upload_mb: 100,
      })
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("submits a query via src/api.js, streams SSE meta/token, and renders §10 evidence", async () => {
    class SmokeXHR {
      open(method, url) {
        this.method = method;
        this.url = url;
      }
      setRequestHeader() {}
      abort() {
        this.onabort?.();
      }
      send(body) {
        this.request = JSON.parse(body);
        this.status = 200;
        this.responseText =
          "event: meta\ndata: " +
          JSON.stringify({
            routing: { complexity: "complex", retrieval_depth: 2 },
            evidence: [
              {
                source: "rfc8446.pdf",
                page: 12,
                chunk_id: "chunk-tls-12",
                level: 2,
                score: 0.94,
                text: "TLS 1.3 removes obsolete cipher suites.",
              },
            ],
            latency_ms: 55,
          }) +
          "\n\n" +
          'event: token\ndata: {"text":"TLS 1.3 "}\n\n' +
          'event: token\ndata: {"t":"simplifies handshakes."}\n\n' +
          "event: done\ndata: {}\n\n";
        this.onprogress?.();
        this.onload?.();
      }
    }
    vi.stubGlobal("XMLHttpRequest", SmokeXHR);

    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByText("gemini connected")).toBeInTheDocument();

    await user.type(
      screen.getByRole("textbox", { name: "Prompt" }),
      "How does TLS 1.3 differ?"
    );
    await user.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("TLS 1.3 simplifies handshakes.")).toBeInTheDocument();
    expect(screen.getByText("Complex · L2 · 1 source · 55ms")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Sources" }));
    expect(screen.getByText("rfc8446.pdf")).toBeInTheDocument();
    expect(screen.getByText(/p\. 12/)).toBeInTheDocument();
    expect(screen.getByText(/chunk-tls-12/)).toBeInTheDocument();
    expect(screen.getByText("L2 · Root")).toBeInTheDocument();
    expect(screen.getByText("94%")).toBeInTheDocument();
  });

  it("handles SSE error event during chat flow", async () => {
    class SseErrorXHR {
      open() {}
      setRequestHeader() {}
      abort() {}
      send() {
        this.status = 200;
        this.responseText =
          'event: error\ndata: {"message":"Could not process document: corrupt pdf"}\n\n' +
          "event: done\ndata: {}\n\n";
        this.onprogress?.();
        this.onload?.();
      }
    }
    vi.stubGlobal("XMLHttpRequest", SseErrorXHR);

    const user = userEvent.setup();
    render(<App />);

    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "Summarize file");
    await user.click(screen.getByRole("button", { name: "Send message" }));

    expect(
      await screen.findByText("Could not process document: corrupt pdf")
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled();
  });
});
