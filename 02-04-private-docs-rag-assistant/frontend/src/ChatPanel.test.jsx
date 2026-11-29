// Component test: render ChatPanel in a fake browser and interact like a user would.
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import ChatPanel from "./components/ChatPanel.jsx";
import * as api from "./api.js";

afterEach(() => vi.restoreAllMocks());

const props = { hasDocuments: true, models: ["gemma3:4b", "qwen2.5:7b"], defaultModel: "gemma3:4b", onError: vi.fn() };

describe("ChatPanel", () => {
  it("disables the question box until a document is loaded", () => {
    render(<ChatPanel {...props} hasDocuments={false} />);
    expect(screen.getByLabelText("Your question")).toBeDisabled();
  });

  it("shows the answer with expandable sources and reuses the session id", async () => {
    const ask = vi.spyOn(api, "ask").mockResolvedValue({
      answer: "Smoking is not permitted in company vehicles.",
      session_id: "s1",
      standalone_question: "Can I smoke in company vehicles?",
      sources: [{ n: 1, source: "policies.txt", chunk: 4, page: null, text: "Smoking Policy ..." }],
    });
    render(<ChatPanel {...props} />);
    const user = userEvent.setup();

    await user.type(screen.getByLabelText("Your question"), "Can I smoke in company vehicles?");
    await user.click(screen.getByRole("button", { name: "Send" }));

    expect(await screen.findByText(/not permitted in company vehicles/)).toBeInTheDocument();
    expect(screen.getByText("Sources (1)")).toBeInTheDocument();

    // second question continues the same conversation
    await user.type(screen.getByLabelText("Your question"), "And where?");
    await user.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(ask).toHaveBeenCalledTimes(2));
    expect(ask.mock.calls[1][0].session_id).toBe("s1");
  });

  it("sends the chosen model and the grounded switch", async () => {
    const ask = vi.spyOn(api, "ask").mockResolvedValue({ answer: "x", session_id: "s", sources: [], standalone_question: "q" });
    render(<ChatPanel {...props} />);
    const user = userEvent.setup();

    await user.selectOptions(screen.getByRole("combobox"), "qwen2.5:7b");
    await user.click(screen.getByLabelText("Grounded answers"));
    await user.type(screen.getByLabelText("Your question"), "q");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(ask).toHaveBeenCalled());
    expect(ask.mock.calls[0][0]).toMatchObject({ model: "qwen2.5:7b", grounded: false });
  });

  it("reports errors instead of crashing", async () => {
    vi.spyOn(api, "ask").mockRejectedValue(new Error("Cannot reach Ollama"));
    const onError = vi.fn();
    render(<ChatPanel {...props} onError={onError} />);
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Your question"), "hello");
    await user.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(onError).toHaveBeenCalledWith("Cannot reach Ollama"));
  });
});
