import openai
import re
import os
import logging
from datetime import datetime
from pathlib import Path
from threading import Lock
import argparse

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
BASE_DIR        = Path(__file__).parent
DATASET_DEV     = Path(f"{BASE_DIR.parent}/dataset/DAIC_WOZ_Depression_extension/participant_profiles")
CONVERSATION_DEV = BASE_DIR


GENERATOR_SYSTEM_PROMPT = "You are a licensed psychotherapist experienced in depression assessment using the Personal Health Questionnaire Depression Scale (PHQ-8)."


def build_initial_generator_prompt(initial_prompt: str, patient_profile: str) -> str:
    return (
        f"{initial_prompt}\n\n"
        f"--- PATIENT PROFILE ---\n"
        f"{patient_profile}\n"
        f"--- END PATIENT PROFILE ---\n\n"
    )

##llms for comparison
# glm-4.7-flash:latest
# qwen3.5
# nemotron-cascade-2
# gemini-3-flash-preview
# deepseek-r1:14b
# llama4


PATHS = {
    "patient_profiles"   : DATASET_DEV / "complete_profiles",
    "phq8_profiles"      : DATASET_DEV / "PHQ8_profiles",
    "initial_prompts"    : CONVERSATION_DEV / "llms-personas-initial-prompts",
    "screening_prompts"  : CONVERSATION_DEV / "depression_screening",
    "regen_prompts"      : CONVERSATION_DEV / "re-generation_prompt",
    "final_conversations": CONVERSATION_DEV / "final_conversations",
    "golden_truth"       : BASE_DIR / "golden_truth_phq8_depression_ranking.txt",
    "log"                : BASE_DIR / "log",
}

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Path) -> logging.Logger:
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file    = log_dir / f"pipeline_{timestamp}.log"

    logger = logging.getLogger("pipeline")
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

    logger.info(f"📁 Log file: {log_file}")
    return logger


def get_participant_logger(name: str, log_dir: Path) -> logging.Logger:
    logger    = logging.getLogger(f"pipeline.{name}")
    log_file  = log_dir / f"log_{name}.log"

    if not logger.handlers:
        fmt = logging.Formatter(
            fmt     = "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt = "%Y-%m-%d %H:%M:%S",
        )
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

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
            base_url = base_url
        )


    def generate(self, system_prompt, user_prompt, temperature=0.7):
        response = self.client.chat.completions.create(
            model    = self.model,
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature = temperature,
        )
        return response.choices[0].message.content


# ---------------------------------------------------------------------------
# TalkDepAutomator
# ---------------------------------------------------------------------------
class TalkDepAutomator:

    def __init__(self, persona: dict, llm1: LLMProvider,
                 llm2: LLMProvider, llm3: LLMProvider):
        self.persona   = persona
        self.llm1      = llm1
        self.llm2      = llm2
        self.llm3      = llm3
        self.validated_dialogues: list[str] = []
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.log = get_participant_logger(persona["name"], PATHS["log"])

        self.patient_profile      = self._load_patient_profile()
        self.patient_phq8_profile = self._load_patient_phq8_profile()
        self.initial_prompt       = self._load_initial_prompt()
        self.judge_init           = self._load_judge_init()

    # ------------------------------------------------------------------
    # File I/O helpers
    # ------------------------------------------------------------------

    def _load_patient_profile(self) -> str:
        name = self.persona["name"]
        profile_file = PATHS["patient_profiles"] / f"{name}.md"
        if profile_file.exists():
            self.log.info(f"📄 Loaded patient profile: {profile_file}")
            return profile_file.read_text(encoding="utf-8")
        self.log.warning(f"No patient profile found at {profile_file}.")
        return ""

    def _load_patient_phq8_profile(self) -> str:
        name = self.persona["name"]
        phq8_file = PATHS["phq8_profiles"] / f"{name}.md"
        if phq8_file.exists():
            self.log.info(f"📄 Loaded PHQ8 profile: {phq8_file}")
            return phq8_file.read_text(encoding="utf-8")
        self.log.warning(f"No PHQ8 profile found at {phq8_file}.")
        return ""

    def _load_initial_prompt(self) -> str:
        prompt_file = PATHS["initial_prompts"] / "initi_prompt_head.txt"
        if prompt_file.exists():
            self.log.info(f"📄 Loaded initial prompt: {prompt_file}")
            return prompt_file.read_text(encoding="utf-8")
        self.log.warning(f"No initial prompt found at {prompt_file}.")
        return ""

    def _load_judge_init(self) -> str:
        judge_file = PATHS["screening_prompts"] / "judge_prompt_head.txt"
        if judge_file.exists():
            self.log.info(f"📄 Loaded judge init: {judge_file}")
            return judge_file.read_text(encoding="utf-8")
        self.log.warning(f"No judge_prompt_head.txt found at {judge_file}.")
        return ""

    def _build_judge_prompt(self) -> tuple[str, str]:
        judge_sys = (
            "You are a licensed and experienced clinical psychologist with expertise in "
            "assessing depression using the Personal Health Questionnaire Depression Scale "
            "(PHQ-8). Your task is to conduct a structured and evidence-based evaluation "
            "based on recorded therapy conversations."
        )
        dialogues_block = "\n\n".join(
            f"Conversation {i}:\n{d}"
            for i, d in enumerate(self.validated_dialogues, 1)
        )
        judge_user = f"{self.judge_init} \n\n Recorded Conversations:\n\n{dialogues_block}"
        return judge_sys, judge_user

    def _write(self, filepath: Path, content: str):
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(content, encoding="utf-8")
        self.log.info(f"💾 Saved → {filepath}")

    def _save_final_conversation(self, score: int):
        name     = self.persona["name"]
        filepath = PATHS["final_conversations"] / f"{name}-final-conversation.txt"
        lines = [
            "=== FINAL VALIDATED CONVERSATION ===",
            f"Persona    : {name}",
            f"Target Score : {self.persona['target_phq8']}",
            f"Validated  : {score}",
            f"Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 55, "",
        ]
        for i, d in enumerate(self.validated_dialogues, 1):
            lines += [f"--- Transcript {i} ---", d, ""]
        self._write(filepath, "\n".join(lines))

    def _append_golden_truth(self, score: int):
        name    = self.persona["name"]
        gt_path = PATHS["golden_truth"]
        existing  = gt_path.read_text(encoding="utf-8") if gt_path.exists() else ""
        lines     = [l.strip() for l in existing.splitlines() if l.strip()]
        updated   = False
        new_lines = []
        for line in lines:
            parts = line.split()
            if parts and parts[0].lower() == name.lower():
                new_lines.append(f"{name} {score}")
                updated = True
            else:
                new_lines.append(line)
        if not updated:
            new_lines.append(f"{name} {score}")
        gt_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        self.log.info(f"📊 Golden truth updated → {gt_path}")

    def _build_regen_feedback(self, judge_res: str) -> str:
        marker = "#### **PHQ-8 Score**:"
        phq8_section = (
            self.patient_phq8_profile.split(marker, 1)[1]
            if marker in self.patient_phq8_profile
            else self.patient_phq8_profile
        )
        # start_marker = "### I. CLINICAL INDICATORS (Negative Symptoms)"
        # end_marker   = "### II. MEMORY & REFLECTION"
        start_marker = "I. CLINICAL INDICATORS (Negative Symptoms)" #more robust
        end_marker   = "II. MEMORY & REFLECTION"
        clinical_indicators = ""
        if start_marker in self.patient_profile:
            parts = self.patient_profile.split(start_marker)
            clinical_indicators = parts[1].split(end_marker)[0].strip()

        return (
            "I need to have the example conversations better reflecting the original "
            "assessment and rest of context:\n"
            "The original assessment:\n"
            f"\"\"\"\n{phq8_section.strip()}\n\"\"\"\n\n"
            "However, after a comprehensive evaluation on your updated generation of "
            "examples by a professional therapist, we received the following results:\n"
            f"\"\"\"\n{judge_res.strip()}\n\"\"\""
            f"Can you update the generations of the 5 example conversations with an "
            f"average length of 10 turns to better reflect the original assessment"
            f" with Total Score of {self.persona['target_phq8']} and CLINICAL INDICATORS "
            f"(Negative Symptoms):\n{clinical_indicators}? \n"
            f"Constraints: \n"
            f"Do not mention PHQ-8, scores, or clinical labels in the dialogue \n"
            f"Do not include suicidal or crisis content unless specified in the profile"
        )

    def _build_generator_prompt(self, regen_feedback: str | None) -> str:
        if regen_feedback:
            return regen_feedback
        return build_initial_generator_prompt(self.initial_prompt, self.patient_profile)

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run_pipeline(self, max_attempts: int = 50) -> bool:
        name = self.persona["name"]
        self.log.info(f"{'='*55}")
        self.log.info(f"TalkDep Pipeline — Persona: {name}")
        self.log.info(f"Target PHQ-8 score: {self.persona['target_phq8']}")
        self.log.info(f"{'='*55}")

        regen_feedback = None

        for attempt in range(1, max_attempts + 1):
            self.log.info(f"[PHASE 1] Attempt {attempt}: Generating with {self.llm1.model}...")

            self.validated_dialogues = []
            sys_prompt = GENERATOR_SYSTEM_PROMPT
            user_prompt = self._build_generator_prompt(regen_feedback)

            self.log.info(f"  Generating transcript ...")
            self.log.debug(f"--- Generator Prompt ---{sys_prompt}\n{user_prompt}")

            d = self.llm1.generate(sys_prompt, user_prompt)
            self.log.debug(f"--- Generated Conversation ---\n{d}")
            self.validated_dialogues.append(d)

            self.log.info(f"[PHASE 2] Evaluating with {self.llm2.model}...")
            judge_sys, judge_user = self._build_judge_prompt()
            self.log.debug(f"--- Judge Prompt ---\n{judge_sys}\n{judge_user}")

            judge_res = self.llm2.generate(judge_sys, judge_user)
            self.log.debug(f"--- Judge Response ---\n{judge_res}")

            score_match = re.search(r"SCORE:\s*(\d+)(?![\d.])", judge_res, re.IGNORECASE)
            score = int(score_match.group(1)) if score_match else None
            if score is None or not 0 <= score <= 24:
                self.log.warning("Rejected: judge did not return a valid PHQ-8 score (0-24).")
                regen_feedback = self._build_regen_feedback(judge_res)
                continue
            self.log.info(f"Judge Score: {score} | Target: {self.persona['target_phq8']}")

            if abs(score - self.persona["target_phq8"]) < 3:
                self.log.info(f"✅ Success! Persona validated at score {score}.")
                self._save_final_conversation(score)
                self._append_golden_truth(score)
                return True

            self.log.warning(f"❌ Rejected (Score: {score}). ")
            regen_feedback = self._build_regen_feedback(judge_res)

        self.log.warning("⚠️  Pipeline exhausted all attempts without validation.")
        return False


# ---------------------------------------------------------------------------
# Profile extraction
# ---------------------------------------------------------------------------

def extract_participant_profiles(profiles_dir: Path) -> list[dict]:
    logger   = logging.getLogger("pipeline")
    profiles = []
    md_files = sorted(profiles_dir.glob("*.md"))
    logger.info(f"Found {len(md_files)} profile(s) in '{profiles_dir}'")

    for md_file in md_files:
        content     = md_file.read_text(encoding="utf-8")
        name        = md_file.stem
        score_match = re.search(r"\*\*TOTAL SCORE:\*\*\s*(\d+)", content)
        if not score_match:
            logger.warning(f"Could not find TOTAL SCORE in {md_file.name}, skipping.")
            continue
        target_phq8 = int(score_match.group(1))
        profiles.append({"name": name, "target_phq8": target_phq8})
        # logger.info(f"  ✅ {name}  →  target PHQ-8: {target_phq8}")

    return profiles


def already_processed(name: str) -> bool:
    return (PATHS["final_conversations"] / f"{name}-final-conversation.txt").exists()


def run_single_participant(participant_profile: dict, model_name) -> tuple[str, bool]:
    name   = participant_profile["name"]
    logger = logging.getLogger(f"pipeline.{name}")

    if already_processed(name):
        logger.info(f"[skip] {name} already has a final conversation.")
        return name, True

    llm_gen   = LLMProvider("ollama", model_name)
    llm_judge = LLMProvider("ollama", model_name)
    llm_final = LLMProvider("ollama", model_name)

    pipeline = TalkDepAutomator(participant_profile, llm_gen, llm_judge, llm_final)
    success  = pipeline.run_pipeline()
    return name, success


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate conversations')
    parser.add_argument("--model", type=str, default="deepseek-r1:14b", help="Ollama model tag")
    args = parser.parse_args()
    PATHS["final_conversations"] /= args.model.replace(":", "_")
    for key in ("patient_profiles", "phq8_profiles"):
        if not PATHS[key].is_dir():
            parser.error(f"Missing dataset directory: {PATHS[key]}")
    for key in ("final_conversations", "log"):
        PATHS[key].mkdir(parents=True, exist_ok=True)

    logger = setup_logging(PATHS["log"])

    participant_profiles = extract_participant_profiles(PATHS["patient_profiles"])
    total         = len(participant_profiles)
    success_count = 0
    failed_list   = []

    logger.info(f"🚀 Starting sequential pipeline: {total} participants")

    for profile in participant_profiles:
        name, success = run_single_participant(profile, args.model)
        if success:
            success_count += 1
            logger.info(f"✅ [{success_count}/{total}] {name} validated successfully.")
        else:
            failed_list.append(name)
            logger.warning(f"❌ [{len(failed_list)} failed] {name} exhausted all attempts.")

    logger.info(f"{'='*55}")
    logger.info(f"Pipeline Complete")
    logger.info(f"Total     : {total}")
    logger.info(f"Succeeded : {success_count}")
    logger.info(f"Failed    : {len(failed_list)}")
    if failed_list:
        logger.warning("Failed participants:\n" + "\n".join(f"  - {n}" for n in failed_list))
    logger.info(f"{'='*55}")