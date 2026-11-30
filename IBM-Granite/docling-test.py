import base64
import mimetypes
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from openai import OpenAI

VLLM_BASE_URL = "http://localhost:8000/v1"
API_KEY = "EMPTY"
OUTPUT_DIR = Path("./output-llm-compressor-wint-a16-altered-mtp")
PROMPT = "<doclang>"


def encode_image(image_path: Path) -> str:
    mime_type = mimetypes.guess_type(image_path)[0] or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def parse_page(
    client: OpenAI,
    model_id: str,
    image_path: Path,
    prompt: str = PROMPT,
) -> dict[str, str | int | float]:
    image_url = encode_image(image_path)
    t0 = time.perf_counter()

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        temperature=0.0,
        max_tokens=16384,
        extra_body={"skip_special_tokens": False},
    )

    elapsed = time.perf_counter() - t0
    raw_doclang = response.choices[0].message.content or ""
    completion_tokens = response.usage.completion_tokens if response.usage else 0

    # Create per-file output folder: ./output/<stem>/
    item_out_dir = OUTPUT_DIR / image_path.stem
    item_out_dir.mkdir(parents=True, exist_ok=True)

    # Save raw DocLang XML
    (item_out_dir / f"{image_path.stem}.doclang.xml").write_text(raw_doclang, encoding="utf-8")

    markdown_text = ""
    if raw_doclang.strip():
        doc = DocLangDocDeserializer().deserialize_str(raw_doclang)
        markdown_text = doc.export_to_markdown()

        # Save Markdown, HTML, and structured Docling JSON
        doc.save_as_markdown(item_out_dir / f"{image_path.stem}.md")
        doc.save_as_html(item_out_dir / f"{image_path.stem}.html")
        doc.save_as_json(item_out_dir / f"{image_path.stem}.json")

    return {
        "page": image_path.name,
        "out_dir": str(item_out_dir),
        "elapsed_s": round(elapsed, 3),
        "tokens": completion_tokens,
        "tok_per_s": round(completion_tokens / elapsed, 1) if elapsed > 0 else 0.0,
        "markdown": markdown_text,
    }


def run_test(image_paths: list[str], max_workers: int = 8) -> None:
    client = OpenAI(base_url=VLLM_BASE_URL, api_key=API_KEY)
    model_id = client.models.list().data[0].id
    print(f"Connected to vLLM model: {model_id}\n")

    paths = [Path(p) for p in image_paths]
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(lambda p: parse_page(client, model_id, p), paths))

    total_time = time.perf_counter() - t_start

    for res in results:
        print(f"=== {res['page']} ({res['elapsed_s']}s | {res['tokens']} tok | {res['tok_per_s']} tok/s) ===")
        print(f"Saved to: {res['out_dir']}/")
        print(str(res["markdown"])[:600])
        print("=" * 60 + "\n")

    print(f"Total batch time for {len(paths)} page(s): {total_time:.2f}s ({len(paths) / total_time:.2f} pages/s)")


if __name__ == "__main__":
    test_images = ["Data/RC.jpg", "Data/page_1_1_sign.jpg", "Data/voucher_1_page-0001.jpg"]
    run_test(test_images, max_workers=8)