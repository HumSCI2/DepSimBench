import os
import asyncio
import openai
import httpx
from pathlib import Path
import argparse

BASE_DIR = Path(__file__).parent

PATHS = {
    "final_conversations"         : BASE_DIR / "final_conversations",
    "final_conversations_refined" : BASE_DIR / "final_conversations_refined",
}

# ---------------------------------------------------------------------------
# LLMProvider (Optimized for Async and Context Management)
# ---------------------------------------------------------------------------
class LLMProvider:
    def __init__(self, provider="ollama", model="llama3.1:8b", api_key=None, base_url=None):
        self.provider = provider
        self.model    = model

        ollama_host = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")

        if provider == "ollama" and not base_url:
            base_url = f"http://{ollama_host}/v1"

        # Use AsyncOpenAI for non-blocking I/O
        self.client = openai.AsyncOpenAI(
            api_key  = api_key or "ollama",
            base_url = base_url,
            timeout  = httpx.Timeout(1800.0, connect=10.0),  # 30 mins
        )

    async def generate(self, system_prompt, user_prompt, temperature=0.0):
        try:
            response = await self.client.chat.completions.create(
                model       = self.model,
                messages    = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature = temperature,
                # # extra_body allows passing specific parameters to Ollama
                # extra_body={
                #     "options": {
                #         "num_ctx": 8192,      # Increase context window for large files
                #         "num_predict": 4096,  # Limit max output tokens to prevent infinite loops
                #         "top_k": 20,
                #         "top_p": 0.9
                #     }
                # }
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"  [Error] LLM Generation failed: {e}")
            return ""

# ---------------------------------------------------------------------------
# Extraction Logic
# ---------------------------------------------------------------------------
# async def extract_conversations_from_text(raw_text: str, llm: LLMProvider) -> list[str]:
#     system_prompt = "You are a text extraction assistant."
    
#     user_prompt = f"""The input text contains MULTIPLE conversations.
#     Task: Extract ONLY dialogue lines starting with **Therapist:** or **Patient:**.
#     Separate blocks with [CONVERSATION_BREAK].
    
#     Text:
#     {raw_text}"""

#     result = await llm.generate(system_prompt, user_prompt)

#     conversations = [
#         block.strip()
#         for block in result.split("[CONVERSATION_BREAK]")
#         if block.strip()
#     ]

#     return [
#         f"--- Conversation {i} ---\n{conv}"
#         for i, conv in enumerate(conversations, start=1)
#     ]


async def extract_conversations_from_text(raw_text: str, llm: LLMProvider) -> list[str]:
    system_prompt = "You are a text extraction assistant. Your task is to extract conversations with multiple dialogues between two speakers."
    

    user_prompt = f"""The input text contains MULTIPLE conversations'.

    Your task:
    1. Identify each separate conversation block
    2. For each block, extract ONLY the therapist-patient dialogue lines
    3. Keep only lines that start with **Therapist:** or **Patient:**
    4. Remove ALL assessment analysis sections, headers, metadata, and any other non-dialogue content
    5. Preserve the original wording of each dialogue line exactly as written
    6. Separate each conversation block with a clear delimiter: [CONVERSATION_BREAK]

    Output format:
    [CONVERSATION_BREAK]
    **Therapist:** ...
    **Patient:** ...
    [CONVERSATION_BREAK]
    **Therapist:** ...
    **Patient:** ...

    Do NOT add, summarize, or modify any dialogue content. Output only the raw conversation lines.

    Here is the text:

    {raw_text}"""
    
    result = await llm.generate(system_prompt, user_prompt)

    conversations = [
        block.strip()
        for block in result.split("[CONVERSATION_BREAK]")
        if block.strip()
    ]

    return [
        f"--- Conversation {i} ---\n{conv}"
        for i, conv in enumerate(conversations, start=1)
    ]

# ---------------------------------------------------------------------------
# Processing (Async File Handling)
# ---------------------------------------------------------------------------
async def process_single_file(filepath: Path, output_dir: Path, llm: LLMProvider, semaphore: asyncio.Semaphore):
    """Processes a single file with a semaphore to prevent crashing the local GPU/Ollama."""
    async with semaphore:
        out_path = output_dir / f"{filepath.stem}_refined.txt"

        if out_path.exists():
            print(f"Skipping: {out_path.name} (Already exists)")
            return

        print(f"Started: {filepath.name}")
        # Use a thread pool for file I/O to keep the loop moving
        raw_text = await asyncio.to_thread(filepath.read_text, encoding="utf-8")

        conversations = await extract_conversations_from_text(raw_text, llm)
        
        if conversations:
            output_content = "\n\n".join(conversations)
            await asyncio.to_thread(out_path.write_text, output_content, encoding="utf-8")
            print(f"  Finished: {filepath.name} -> {len(conversations)} conversations.")
        else:
            print(f"  Warning: No content extracted for {filepath.name}")

async def main():
    parser = argparse.ArgumentParser(description="Refine final conversations")
    parser.add_argument("--model", type=str, default="deepseek-r1:14b", help="Ollama generator model tag")
    
    parser.add_argument(
        "--refiner", type=str, default="deepseek-r1:14b",
        help="use which model to refine (extract the conversations)",
    )
    # Added a worker limit so you don't overwhelm your GPU
    parser.add_argument(
        "--workers", type=int, default=2,
        help="Number of files to process simultaneously",
    )
    args = parser.parse_args()

    safe_model = args.model.replace(":", "_")
    input_dir  = PATHS["final_conversations"]         / safe_model
    output_dir = PATHS["final_conversations_refined"] / safe_model
    output_dir.mkdir(parents=True, exist_ok=True)

    llm_refine = LLMProvider("ollama", args.refiner)
    
    txt_files = list(input_dir.glob("*.txt"))
    print(f"Found {len(txt_files)} file(s). Processing with {args.workers} concurrent workers...")

    # Semaphore limits how many LLM calls run at once to prevent VRAM crashes
    semaphore = asyncio.Semaphore(args.workers)
    
    tasks = [
        process_single_file(f, output_dir, llm_refine, semaphore) 
        for f in txt_files
    ]
    
    await asyncio.gather(*tasks)

if __name__ == "__main__":
    asyncio.run(main())