import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import InputBar from "../src/components/InputBar.jsx";
import InspectorDrawer from "../src/components/InspectorDrawer.jsx";
import MessageItem from "../src/components/MessageItem.jsx";

describe("InputBar (query submission)", () => {
  it("submits on Send click and Enter key, and disables empty submissions", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    const onChange = vi.fn();

    const { rerender } = render(
      <InputBar
        value=""
        onChange={onChange}
        onSend={onSend}
        onStop={vi.fn()}
        onPick={vi.fn()}
        onRemoveFile={vi.fn()}
        busy={false}
        canSend={false}
        scope="all"
        onScopeChange={vi.fn()}
        hasFiles={false}
      />
    );

    const sendBtn = screen.getByRole("button", { name: "Send message" });
    expect(sendBtn).toBeDisabled();

    const promptInput = screen.getByRole("textbox", { name: "Prompt" });
    await user.type(promptInput, "What is GRAFT?");
    expect(onChange).toHaveBeenCalled();

    rerender(
      <InputBar
        value="What is GRAFT?"
        onChange={onChange}
        onSend={onSend}
        onStop={vi.fn()}
        onPick={vi.fn()}
        onRemoveFile={vi.fn()}
        busy={false}
        canSend={true}
        scope="all"
        onScopeChange={vi.fn()}
        hasFiles={false}
      />
    );

    await user.click(screen.getByRole("button", { name: "Send message" }));
    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "{Enter}");
    expect(onSend).toHaveBeenCalledTimes(2);
  });

  it("shows Stop button while busy", async () => {
    const user = userEvent.setup();
    const onStop = vi.fn();

    render(
      <InputBar
        value="Running"
        onChange={vi.fn()}
        onSend={vi.fn()}
        onStop={onStop}
        onPick={vi.fn()}
        onRemoveFile={vi.fn()}
        busy={true}
        canSend={true}
        scope="all"
        onScopeChange={vi.fn()}
        hasFiles={false}
      />
    );

    await user.click(screen.getByRole("button", { name: "Stop generation" }));
    expect(onStop).toHaveBeenCalledTimes(1);
  });
});

describe("InspectorDrawer (evidence shape & trace)", () => {
  it("renders all §10 EvidenceItem fields (source, page, chunk_id, level, score)", () => {
    const activeMessage = {
      id: "m1",
      role: "assistant",
      evidence: [
        {
          source: "attention.pdf",
          page: 4,
          chunk_id: "chunk-42",
          level: 1,
          score: 0.87,
          text: "Scaled dot-product attention.",
        },
      ],
      module_results: [],
      routing: { complexity: "moderate", retrieval_depth: 1 },
    };

    render(
      <InspectorDrawer
        activeMessage={activeMessage}
        isOpen={true}
        onClose={vi.fn()}
        activeTab="sources"
        onTabChange={vi.fn()}
      />
    );

    expect(screen.getByText("attention.pdf")).toBeInTheDocument();
    expect(screen.getByText(/p\. 4/)).toBeInTheDocument();
    expect(screen.getByText(/chunk-42/)).toBeInTheDocument();
    expect(screen.getByText("L1 · Summary")).toBeInTheDocument();
    expect(screen.getByText("87%")).toBeInTheDocument();
    expect(screen.getByText("Scaled dot-product attention.")).toBeInTheDocument();
  });
});

describe("MessageItem (routing complexity badges & streaming/error states)", () => {
  it.each([
    ["simple", 0, "Simple", "L0"],
    ["moderate", 1, "Moderate", "L1"],
    ["complex", 2, "Complex", "L2"],
  ])(
    "renders routing telemetry for %s complexity",
    (complexity, retrievalDepth, expectedLabel, expectedDepth) => {
      const { container } = render(
        <MessageItem
          message={{
            id: `msg-${complexity}`,
            role: "assistant",
            text: "Answer text",
            routing: { complexity, retrieval_depth: retrievalDepth },
            evidence: [{ source: "doc.pdf" }],
            latency_ms: 42,
          }}
          queryText="test"
          busy={false}
        />
      );

      expect(container.querySelector(`.complexity-dot.${complexity}`)).toBeInTheDocument();
      expect(
        screen.getByText(`${expectedLabel} · ${expectedDepth} · 1 source · 42ms`)
      ).toBeInTheDocument();
    }
  );

  it("renders streaming indicator while busy and error state when SSE error occurs", () => {
    const { container, rerender } = render(
      <MessageItem
        message={{ id: "m-stream", role: "assistant", text: "", routing: null, evidence: [] }}
        queryText="q"
        busy={true}
      />
    );
    expect(screen.getByText("Synthesizing…")).toBeInTheDocument();

    rerender(
      <MessageItem
        message={{
          id: "m-stream",
          role: "assistant",
          text: "Partial streamed text",
          routing: { complexity: "simple", retrieval_depth: 0 },
          evidence: [],
        }}
        queryText="q"
        busy={true}
      />
    );
    expect(screen.getByText("Partial streamed text")).toBeInTheDocument();

    rerender(
      <MessageItem
        message={{
          id: "m-stream",
          role: "assistant",
          text: "Something went wrong while processing the chat",
          error: true,
          routing: { complexity: "simple", retrieval_depth: 0 },
          evidence: [],
        }}
        queryText="q"
        busy={false}
      />
    );
    expect(container.querySelector("article.is-error")).toBeInTheDocument();
    expect(
      screen.getByText("Something went wrong while processing the chat")
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Trace/i })).not.toBeInTheDocument();
  });
});
