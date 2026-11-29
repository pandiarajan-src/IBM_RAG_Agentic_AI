// Tests for api.js. We replace the browser's fetch() with a fake, so no server is needed.
import { afterEach, describe, expect, it, vi } from "vitest";
import { ask, deleteDocument, request, uploadDocument } from "./api.js";

const reply = (status, body) => Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });

afterEach(() => vi.restoreAllMocks());

describe("request", () => {
  it("returns parsed JSON on success", async () => {
    vi.stubGlobal("fetch", vi.fn(() => reply(200, { hello: "world" })));
    expect(await request("/api/x")).toEqual({ hello: "world" });
  });

  it("returns null for 204 No Content", async () => {
    vi.stubGlobal("fetch", vi.fn(() => reply(204, null)));
    expect(await deleteDocument("abc")).toBeNull();
  });

  it("throws the server's detail message", async () => {
    vi.stubGlobal("fetch", vi.fn(() => reply(502, { detail: "Cannot reach Ollama" })));
    await expect(request("/api/x")).rejects.toThrow("Cannot reach Ollama");
  });

  it("joins validation errors (a list) into one message", async () => {
    vi.stubGlobal("fetch", vi.fn(() => reply(422, { detail: [{ msg: "too short" }, { msg: "bad model" }] })));
    await expect(request("/api/x")).rejects.toThrow("too short; bad model");
  });

  it("has a fallback message when the error is not JSON", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve({ ok: false, status: 500, json: () => Promise.reject(new Error("no")) })));
    await expect(request("/api/x")).rejects.toThrow("Request failed (500)");
  });
});

describe("endpoints", () => {
  it("ask() POSTs JSON", async () => {
    const fetchMock = vi.fn(() => reply(200, { answer: "ok" }));
    vi.stubGlobal("fetch", fetchMock);
    await ask({ question: "hi", grounded: true });
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/ask");
    expect(options.method).toBe("POST");
    expect(JSON.parse(options.body)).toEqual({ question: "hi", grounded: true });
  });

  it("uploadDocument() sends the file as multipart form data", async () => {
    const fetchMock = vi.fn(() => reply(201, { status: "ingested" }));
    vi.stubGlobal("fetch", fetchMock);
    await uploadDocument(new File(["hello"], "a.txt", { type: "text/plain" }));
    const [, options] = fetchMock.mock.calls[0];
    expect(options.body).toBeInstanceOf(FormData);
    expect(options.body.get("file").name).toBe("a.txt");
  });
});
