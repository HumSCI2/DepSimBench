import openai
import re
import csv
import logging
import threading
from datetime import datetime
from pathlib import Path
import pandas as pd
import os
import argparse
import httpx

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='Generate conversations')
parser.add_argument("--model", type=str, default="gemma3:4b", help="Ollama model tag")

args = parser.parse_args()
safe_model = args.model.replace(":", "_")


BASE_DIR  = Path(__file__).parent
MENTAL_DP = BASE_DIR

PATHS = {
    "final_conversations": MENTAL_DP / "final_conversations_refined"/safe_model,
    "evaluation":          MENTAL_DP / "evaluation",
    "results":             MENTAL_DP / "results",
    "log":                 MENTAL_DP / "log",
}

for key in ("results", "log"):
    PATHS[key].mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Path) -> logging.Logger:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = log_dir / f"phq8_eval_{timestamp}.log"

    logger = logging.getLogger("phq8_eval")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt     = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt = "%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info(f"Log file: {log_file}")
    return logger


# ---------------------------------------------------------------------------
# LLMProvider
# ---------------------------------------------------------------------------

class LLMProvider:
    def __init__(self, provider="openai", model="gpt-4o", api_key=None, base_url=None):
        self.provider = provider
        self.model    = model
        
        # 1. Grab the dynamic host from Slurm, fallback to default if not set
        ollama_host = os.getenv('OLLAMA_HOST', '127.0.0.1:11434')
        
        # 2. Automatically build the correct Ollama URL if provider is ollama
        if provider == "ollama" and not base_url:
            base_url = f"http://{ollama_host}/v1"
        
        self.client = openai.OpenAI(
            api_key  = api_key or "ollama",
            base_url = base_url,
            timeout  = httpx.Timeout(1800.0, connect=10.0),  # 30 mins
        )

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        response = self.client.chat.completions.create(
            model       = self.model,
            messages    = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature = temperature,
        )
        return response.choices[0].message.content


# ---------------------------------------------------------------------------
# PHQ-8 schema
# ---------------------------------------------------------------------------

PHQ8_QUESTIONS = {
    "1. Anhedonia":                         "PHQ8_1_NoInterest",
    "2. Depressed Mood":                    "PHQ8_2_Depressed",
    "3. Sleep Disturbance":                 "PHQ8_3_Sleep",
    "4. Energy/Fatigue":                    "PHQ8_4_Tired",
    "5. Appetite Changes":                  "PHQ8_5_Appetite",
    "6. Negative Self-Worth":               "PHQ8_6_Failure",
    "7. Concentration":                     "PHQ8_7_Concentration",
    "8. Psychomotor Agitation/Retardation": "PHQ8_8_Psychomotor",
}

CSV_COLUMNS = [
    "Participant",
    "Depression_severity",
    "Depression_label",
    "Degree",
    "PHQ8_1_NoInterest",
    "PHQ8_2_Depressed",
    "PHQ8_3_Sleep",
    "PHQ8_4_Tired",
    "PHQ8_5_Appetite",
    "PHQ8_6_Failure",
    "PHQ8_7_Concentration",
    "PHQ8_8_Psychomotor",
    "Raw_response",
    "Reasoning"
]


# ---------------------------------------------------------------------------
# Parser  (parse + map in one pass)
# ---------------------------------------------------------------------------

def parse_phq8_response(participant: str, raw: str) -> dict:
    """
    Parse the LLM output into a structured dict matching CSV_COLUMNS.
    Falls back to -1 for any field that cannot be parsed.
    """
    # Normalise line endings and collapse the raw text to a single line
    # for the stored value, but keep a newline-preserved copy for regex.
    result: dict = {col: -1 for col in CSV_COLUMNS}
    result["Participant"]  = participant
    result["Raw_response"] = raw

    # --- Severity classification ---
    # sev_match = re.search(r"Severity Classification:\s*(.+)", raw, re.IGNORECASE)
    sev_match = re.search(r"Severity Classification:[\s\*](.+)", raw, re.IGNORECASE)
    result["Degree"] = sev_match.group(1).strip() if sev_match else "unknown"

    # --- Total score ---
    # total_score = re.search(r"TOTAL SCORE:[\s\*](\d+)", raw, re.IGNORECASE)
    total_score = re.search(r"TOTAL SCORE:[^\d\-\n]*(-?\d+)(?![\d.])", raw, re.IGNORECASE)
    result["Depression_severity"] = int(total_score.group(1)) if total_score else -1

    reasoning = re.search(r"Reasoning:[\s\*](.+)", raw, re.IGNORECASE)
    result["Reasoning"] = reasoning.group(1).strip() if reasoning else "unknown"

    label_match = re.search(r"Depression label:[^\d\-\n]*(-?\d+)(?![\d.])", raw, re.IGNORECASE)
    result["Depression_label"] = int(label_match.group(1)) if label_match else -1


    # --- Individual PHQ-8 item scores ---
    # Split the normalised single-line version back into segments for matching.
    segments = [s.strip() for s in result["Raw_response"].split("\n")]

    for label, col in PHQ8_QUESTIONS.items():
        # seg = next((s for s in segments if s.lower().startswith(label.lower())), None)
        seg = next((s for s in segments if s.lower().startswith(label.lower()) or s.lower().startswith(label.strip().split(".")[0]+".".lower()) ), None)
        if seg:
            # score_match = re.search(r":\D*(\d+)", seg.strip())
            # score_match = re.search(r":\s*(\d+)$", seg.strip())
            score_match = re.search(r":[^\d\-\n]*(-?\d+)(?![\d.])", seg.strip())
            result[col] = int(score_match.group(1)) if score_match else -1
        else:
            result[col] = -1

    return result


# ---------------------------------------------------------------------------
# CSV writer  (thread-safe)
# ---------------------------------------------------------------------------

def append_to_csv(
    csv_path: Path,
    row: dict,
    write_header: bool,
    lock: threading.Lock,
) -> None:
    """Append one result row to the CSV.  Always called under `lock`."""
    with lock:
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Core evaluation  (one participant)
# ---------------------------------------------------------------------------

def evaluate_participant(
    conv_file:    Path,
    judge_prompt: str,
    llm:          LLMProvider,
    csv_path:     Path,
    csv_lock:     threading.Lock,
    header_written: list,          # mutable single-element list used as flag
    logger:       logging.Logger,
) -> dict | None:
    """
    Load a conversation file, call the LLM judge, parse the PHQ-8 response,
    and immediately write the result row to the CSV before returning.
    """
    participant =  conv_file.stem.split("-")[0]
    p_logger    = logging.getLogger(f"phq8_eval.{participant}")

    try:
        conversation_text = conv_file.read_text(encoding="utf-8")
        p_logger.info(f"Evaluating: {conv_file.name}")

        system_prompt = (
            "You are a licensed and experienced clinical psychologist with expertise "
            "in assessing depression using the Personal Health Questionnaire Depression "
            "Scale (PHQ-8). Your task is to conduct a structured and evidence-based "
            "evaluation based on recorded therapy conversations."
        )
        user_prompt = f"{judge_prompt}\n\nRecorded Conversations:\n\n{conversation_text}"

        raw_response = llm.generate(system_prompt, user_prompt, temperature=0.0)
        p_logger.debug(f"LLM Response:\n{raw_response}")

        # Parse response into structured result
        result = parse_phq8_response(participant, raw_response)
        invalid_fields = []
        if not 0 <= result["Depression_severity"] <= 24:
            invalid_fields.append("Depression_severity")
        if result["Depression_label"] not in (0, 1):
            invalid_fields.append("Depression_label")
        invalid_fields.extend(column for column in PHQ8_QUESTIONS.values()
                              if not 0 <= result[column] <= 3)
        if invalid_fields:
            p_logger.error("Invalid or missing PHQ-8 fields: %s", ", ".join(invalid_fields))
            return None

        p_logger.info(
            f"  Total Score : {result['Depression_severity']} | "
            f"Severity     : {result['Degree']} | "
            f"Label        : {result['Depression_label']}"
        )

        # Write to CSV immediately after this participant is done
        write_header = not header_written[0]
        append_to_csv(csv_path, result, write_header=write_header, lock=csv_lock)
        header_written[0] = True
        p_logger.info(f"  Result saved to CSV -> {csv_path.name}")

        return result

    except Exception as e:
        p_logger.error(f"Failed to evaluate {participant}: {e}", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    result_mapping = False
    csv_path       = PATHS["results"] /f"phq8_prediction_{safe_model}.csv"


    # ------------------------------------------------------------------
    # Mode A: re-map an existing CSV (no LLM calls)
    # ------------------------------------------------------------------
    if result_mapping:
        df      = pd.read_csv(csv_path, usecols=CSV_COLUMNS)
        results = df.to_dict(orient="records")
        for res in results:
            # Re-parse from the stored Raw_response
            reparsed = parse_phq8_response(
                res["Participant"],
                res["Raw_response"],
            )
            res.update(reparsed)
        pd.DataFrame(results).to_csv(csv_path, index=False)
        print(f"Re-mapping complete. Saved to {csv_path}")

    # ------------------------------------------------------------------
    # Mode B: full evaluation run
    # ------------------------------------------------------------------
    else:
        logger = setup_logging(PATHS["log"])

        # Load judge prompt
        judge_prompt_file = PATHS["evaluation"] / "evaluate_prompt_head.txt"
        if not judge_prompt_file.exists():
            logger.error(f"Judge prompt not found: {judge_prompt_file}")
            raise SystemExit(1)
        judge_prompt = judge_prompt_file.read_text(encoding="utf-8")
        logger.info(f"Loaded judge prompt: {judge_prompt_file}")

        # Collect conversation files
        conv_files = sorted(PATHS["final_conversations"].glob("*.txt"))
        logger.info(f"Found {len(conv_files)} conversation file(s)")

        if not conv_files:
            logger.warning("No conversation files found. Exiting.")
            raise SystemExit(0)

        # Shared state for CSV writing
        csv_lock       = threading.Lock()
        header_written = [csv_path.exists()]   # single-element mutable flag

        llm = LLMProvider("ollama", args.model)

        success_count = 0
        failed_list   = []

        logger.info(f"Starting PHQ-8 evaluation: {len(conv_files)} file(s)")
        ## summarise the processed participants
        processed_participants = set()
        if csv_path.exists():
            df_existing = pd.read_csv(csv_path)
            processed_participants = set(df_existing["Participant"].astype(str))
            logger.info(f"Loaded {len(processed_participants)} already processed participants")

        for conv_file in conv_files:
            # participant = conv_file.stem.split("-")[0].replace('Participant', '')
            participant = conv_file.stem.split("-")[0]

            if participant in processed_participants:
                logger.info(f"Skipping {participant} (already evaluated)")
                continue

            result = evaluate_participant(
                conv_file      = conv_file,
                judge_prompt   = judge_prompt,
                llm            = llm,
                csv_path       = csv_path,
                csv_lock       = csv_lock,
                header_written = header_written,
                logger         = logger,
            )
            if result:
                success_count += 1
                logger.info(f"  [{success_count}/{len(conv_files)}] {participant} done.")
            else:
                failed_list.append(participant)
                logger.warning(f"  {participant} failed.")

        logger.info("=" * 55)
        logger.info("Evaluation Complete")
        logger.info(f"Total     : {len(conv_files)}")
        logger.info(f"Succeeded : {success_count}")
        logger.info(f"Failed    : {len(failed_list)}")
        logger.info(f"CSV saved -> {csv_path}")
        if failed_list:
            logger.warning("Failed participants:\n" + "\n".join(f"  - {n}" for n in failed_list))
        logger.info("=" * 55)