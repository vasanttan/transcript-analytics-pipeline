"""
include/data_loader.py
----------------------
Loads the AMI Meeting Corpus from Hugging Face datasets.
The AMI corpus contains ~100 hours of real meeting recordings with
word-level transcripts, speaker turns, and topic annotations —
a publicly available dataset ideal for transcript analytics pipelines.

Dataset card: https://huggingface.co/datasets/edinburghcstr/ami
"""

from typing import List, Dict, Any


def load_ami_dataset(split: str = "validation", max_records: int = 200) -> List[Dict[str, Any]]:
    """
    Downloads the AMI meeting corpus and returns a flat list of
    speaker-turn records ready for the pipeline.

    Each record contains:
        meeting_id       : str   — unique meeting identifier
        turn_id          : str   — unique turn identifier within meeting
        speaker_id       : str   — raw speaker label (will be anonymized downstream)
        text             : str   — transcript text for this turn
        begin_time       : float — turn start time in seconds
        end_time         : float — turn end time in seconds
        duration_seconds : float — derived turn duration
        topic            : str   — topic segment label (if available)
        word_count       : int   — word count (derived)

    Args:
        split:       Dataset split to load — "train", "validation", or "test"
        max_records: Cap on number of turns to load (keeps demo runs fast)

    Returns:
        List of turn-level record dicts
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "Hugging Face 'datasets' library required.\n"
            "Install with: pip install datasets"
        )

    print(f"[DATA_LOADER] Loading AMI corpus — split='{split}', max={max_records}")
    dataset = load_dataset("edinburghcstr/ami", "ihm", split=split, trust_remote_code=True)

    records = []
    for i, item in enumerate(dataset):
        if i >= max_records:
            break

        begin = float(item.get("begin_time", 0))
        end   = float(item.get("end_time",   0))
        text  = item.get("text", "") or ""

        records.append({
            "meeting_id":       item.get("meeting_id", f"MTG_{i:04d}"),
            "turn_id":          f"{item.get('meeting_id', 'MTG')}_{i:06d}",
            "speaker_id":       item.get("speaker_id", "UNKNOWN"),
            "text":             text,
            "begin_time":       begin,
            "end_time":         end,
            "duration_seconds": round(end - begin, 3),
            "topic":            item.get("topic", "general"),
            "word_count":       len(text.split()),
        })

    print(f"[DATA_LOADER] Loaded {len(records)} turn records.")
    return records
