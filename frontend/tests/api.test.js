import { afterEach, describe, expect, it, vi } from "vitest";
import { fmtSize, getExtension, pollFileStatus, sendChat, validate } from "../src/api.js";

describe("api helpers", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("getExtension handles missing dots, leading dots, and uppercase", () => {
    expect(getExtension("report.PDF")).toBe(".pdf");
    expect(getExtension("notes.docx")).toBe(".docx");
    expect(getExtension("README")).toBe("");
    expect(getExtension(".gitignore")).toBe("");
  });

  it("validate accepts pdf/docx/txt including generic octet-stream and empty mime", () => {
    const files = [
      { name: "paper.pdf", type: "application/pdf", size: 1024 },
      { name: "notes.txt", type: "application/octet-stream", size: 15 * 1024 * 1024 },
      { name: "blankmime.docx", type: "", size: 2048 },
      { name: "malware.exe", type: "application/octet-stream", size: 100 },
      { name: "huge.pdf", type: "application/pdf", size: 101 * 1024 * 1024 },
    ];
    const { accepted, errors } = validate(files, []);
    expect(accepted).toHaveLength(3);
    expect(errors).toHaveLength(2);
    expect(errors[0]).toMatch(/use PDF, DOCX or TXT/);
    expect(errors[1]).toMatch(/larger than 100 MB/);

    const custom = validate(
      [{ name: "big.pdf", type: "application/pdf", size: 150 * 1024 * 1024 }],
      [],
      200
    );
    expect(custom.accepted).toHaveLength(1);
    expect(custom.errors).toHaveLength(0);
  });

  it("validate allows retrying a failed upload with the same name and size", () => {
    const existing = [{ id: "1", state: "failed", file: { name: "retry.pdf", size: 1024 } }];
    const { accepted, errors } = validate(
      [{ name: "retry.pdf", type: "application/pdf", size: 1024 }],
      existing
    );
    expect(errors).toHaveLength(0);
    expect(accepted).toHaveLength(1);
  });

  it("fmtSize formats KB and MB cleanly", () => {
    expect(fmtSize(100)).toBe("1 KB");
    expect(fmtSize(2048)).toBe("2 KB");
    expect(fmtSize(2 * 1048576)).toBe("2.0 MB");
  });

  it("pollFileStatus resolves when ready and rejects when failed", async () => {
    let calls = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
      calls += 1;
      if (calls === 1) return Response.json({ status: "parsing" });
      return Response.json({ status: "ready", id: "f1" });
    });
    const res = await pollFileStatus("f1", 5, 1);
    expect(res.status).toBe("ready");

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      Response.json({ status: "failed", error: "Encrypted PDF" })
    );
    await expect(pollFileStatus("f2", 2, 1)).rejects.toThrow(/Encrypted PDF/);
  });

  it("sendChat parses SSE meta, token, error, and done frames via XMLHttpRequest", () => {
    class FakeXHR {
      constructor() {
        this.headers = {};
        this.responseText = "";
        this.status = 200;
      }
      open(method, url) {
        this.method = method;
        this.url = url;
      }
      setRequestHeader(k, v) {
        this.headers[k] = v;
      }
      abort() {
        this.onabort?.();
      }
      send(body) {
        this.body = JSON.parse(body);
        this.responseText =
          'event: meta\r\ndata: {"routing":{"complexity":"simple","retrieval_depth":0},"evidence":[{"source":"a.pdf"}],"latency_ms":12.3}\r\n\r\n' +
          'event: token\ndata: {"text":"Hello "}\n\n' +
          'event: token\ndata: {"t":"world"}\n\n' +
          'event: error\ndata: {"message":"Upstream timeout"}\n\n' +
          'event: done\ndata: {}\n\n';
        this.onprogress?.();
        this.onload?.();
      }
    }

    vi.stubGlobal("XMLHttpRequest", FakeXHR);
    const events = [];
    let doneCalled = false;
    sendChat({
      prompt: "Hi",
      fileIds: ["f1"],
      onEvent: (ev, d) => events.push([ev, d]),
      onError: () => {
        throw new Error("unexpected transport error");
      },
      onDone: () => {
        doneCalled = true;
      },
    });
    expect(doneCalled).toBe(true);
    expect(events[0][0]).toBe("meta");
    expect(events[1][1].text).toBe("Hello ");
    expect(events[2][1].t).toBe("world");
    expect(events[3]).toEqual(["error", { message: "Upstream timeout" }]);
    expect(events[4][0]).toBe("done");
  });

  it("sendChat calls onError on HTTP error responses", () => {
    class ErrorXHR {
      open() {}
      setRequestHeader() {}
      send() {
        this.status = 422;
        this.responseText = JSON.stringify({ detail: "prompt must not be empty" });
        this.onload?.();
      }
    }

    vi.stubGlobal("XMLHttpRequest", ErrorXHR);
    let errMsg = null;
    let doneCalled = false;
    sendChat({
      prompt: "",
      onEvent: () => {},
      onError: (msg) => {
        errMsg = msg;
      },
      onDone: () => {
        doneCalled = true;
      },
    });
    expect(errMsg).toBe("prompt must not be empty");
    expect(doneCalled).toBe(true);
  });
});