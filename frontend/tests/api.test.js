import assert from "node:assert/strict";
import { test } from "node:test";
import { fmtSize, getExtension, pollFileStatus, sendChat, validate } from "../src/api.js";

test("getExtension handles missing dots, leading dots, and uppercase", () => {
  assert.equal(getExtension("report.PDF"), ".pdf");
  assert.equal(getExtension("notes.docx"), ".docx");
  assert.equal(getExtension("README"), "");
  assert.equal(getExtension(".gitignore"), "");
});

test("validate accepts pdf/docx/txt including generic octet-stream and empty mime", () => {
  const files = [
    { name: "paper.pdf", type: "application/pdf", size: 1024 },
    { name: "notes.txt", type: "application/octet-stream", size: 15 * 1024 * 1024 },
    { name: "blankmime.docx", type: "", size: 2048 },
    { name: "malware.exe", type: "application/octet-stream", size: 100 },
    { name: "huge.pdf", type: "application/pdf", size: 101 * 1024 * 1024 },
  ];
  const { accepted, errors } = validate(files, []);
  assert.equal(accepted.length, 3);
  assert.equal(errors.length, 2);
  assert.match(errors[0], /use PDF, DOCX or TXT/);
  assert.match(errors[1], /larger than 100 MB/);

  const custom = validate(
    [{ name: "big.pdf", type: "application/pdf", size: 150 * 1024 * 1024 }],
    [],
    200
  );
  assert.equal(custom.accepted.length, 1);
  assert.equal(custom.errors.length, 0);
});

test("validate allows retrying a failed upload with the same name and size", () => {
  const existing = [{ id: "1", state: "failed", file: { name: "retry.pdf", size: 1024 } }];
  const { accepted, errors } = validate(
    [{ name: "retry.pdf", type: "application/pdf", size: 1024 }],
    existing
  );
  assert.equal(errors.length, 0);
  assert.equal(accepted.length, 1);
});

test("fmtSize formats KB and MB cleanly", () => {
  assert.equal(fmtSize(100), "1 KB");
  assert.equal(fmtSize(2048), "2 KB");
  assert.equal(fmtSize(2 * 1048576), "2.0 MB");
});

test("pollFileStatus resolves when ready and rejects when failed", async (t) => {
  let calls = 0;
  t.mock.method(globalThis, "fetch", async () => {
    calls += 1;
    if (calls === 1) return Response.json({ status: "parsing" });
    return Response.json({ status: "ready", id: "f1" });
  });
  const res = await pollFileStatus("f1", 5, 1);
  assert.equal(res.status, "ready");
  t.mock.restoreAll();

  t.mock.method(globalThis, "fetch", async () =>
    Response.json({ status: "failed", error: "Encrypted PDF" })
  );
  await assert.rejects(pollFileStatus("f2", 2, 1), /Encrypted PDF/);
  t.mock.restoreAll();
});

test("sendChat parses SSE meta, token, and error frames via XMLHttpRequest", async () => {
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
        'event: done\ndata: {}\n\n';
      this.onprogress?.();
      this.onload?.();
    }
  }

  const OriginalXHR = globalThis.XMLHttpRequest;
  globalThis.XMLHttpRequest = FakeXHR;
  try {
    const events = [];
    let doneCalled = false;
    sendChat({
      prompt: "Hi",
      fileIds: ["f1"],
      onEvent: (ev, d) => events.push([ev, d]),
      onError: () => assert.fail("unexpected error"),
      onDone: () => {
        doneCalled = true;
      },
    });
    assert.equal(doneCalled, true);
    assert.equal(events[0][0], "meta");
    assert.equal(events[1][1].text, "Hello ");
    assert.equal(events[2][1].t, "world");
    assert.equal(events[3][0], "done");
  } finally {
    globalThis.XMLHttpRequest = OriginalXHR;
  }
});
