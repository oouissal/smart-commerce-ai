import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ImageUploader } from "../ImageUploader";

afterEach(() => {
  vi.unstubAllGlobals();
});

const PNG = new File(["fake-png-bytes"], "product.png", { type: "image/png" });
const EXE = new File(["MZ"], "evil.exe", { type: "application/x-msdownload" });
const HUGE = new File([new ArrayBuffer(6 * 1024 * 1024)], "big.png", {
  type: "image/png",
});

async function upload(file: File) {
  const input = screen.getByLabelText("Upload image for visual search");
  await userEvent.upload(input, file);
}

describe("ImageUploader", () => {
  it("accepts a PNG and reports it to the parent", async () => {
    const onFile = vi.fn();
    render(<ImageUploader onFile={onFile} />);

    await upload(PNG);

    expect(onFile).toHaveBeenCalledWith(PNG);
    expect(screen.getByTestId("file-name")).toHaveTextContent("product.png");
    expect(screen.queryByTestId("upload-error")).not.toBeInTheDocument();
  });

  it("rejects non-image extensions with a visible error", async () => {
    const onFile = vi.fn();
    render(<ImageUploader onFile={onFile} />);

    // applyAccept:false so the file reaches onChange and our own message
    // renders (the browser's accept filter would otherwise drop it silently).
    await userEvent.upload(screen.getByLabelText("Upload image for visual search"), EXE, {
      applyAccept: false,
    });

    expect(onFile).not.toHaveBeenCalled();
    expect(screen.getByTestId("upload-error")).toHaveTextContent(
      "Only PNG, JPEG or WebP images are allowed.",
    );
  });

  it("rejects files larger than 5 MB", async () => {
    const onFile = vi.fn();
    render(<ImageUploader onFile={onFile} />);

    await upload(HUGE);

    expect(onFile).not.toHaveBeenCalled();
    expect(screen.getByTestId("upload-error")).toHaveTextContent(
      "Image must be smaller than 5 MB.",
    );
  });

  it("clears the previous error after a valid upload", async () => {
    const onFile = vi.fn();
    render(<ImageUploader onFile={onFile} />);

    await userEvent.upload(screen.getByLabelText("Upload image for visual search"), EXE, {
      applyAccept: false,
    });
    expect(screen.getByTestId("upload-error")).toBeInTheDocument();

    await upload(PNG);
    expect(screen.queryByTestId("upload-error")).not.toBeInTheDocument();
    expect(onFile).toHaveBeenCalledTimes(1);
  });

  it("does nothing when the picker is cancelled", async () => {
    const onFile = vi.fn();
    const { container } = render(<ImageUploader onFile={onFile} />);
    const input = screen.getByLabelText("Upload image for visual search") as HTMLInputElement;

    await userEvent.click(input);
    // Simulate cancel: no change event with files.
    expect(container).toBeInTheDocument();
    expect(onFile).not.toHaveBeenCalled();
  });

  it("can be disabled", () => {
    render(<ImageUploader onFile={vi.fn()} disabled />);
    expect(screen.getByLabelText("Upload image for visual search")).toBeDisabled();
  });
});
