import copy
from dataclasses import dataclass, asdict, field
import json
from pathlib import Path
import traceback
from typing import Any, Dict, Iterable, List
from typing import Iterator

@dataclass
class SingleJudgeResult:
    index: str
    score: float
    reason: str
    extra_payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        # asdict handles nested dataclasses and copies containers
        return asdict(self)

    @classmethod
    def from_dict(cls, data_dict: Dict[str, Any]) -> "SingleJudgeResult":
        # Be tolerant of missing keys like extra_payload
        return cls(
            index=str(data_dict["index"]),
            score=float(data_dict["score"]),
            reason=str(data_dict["reason"]),
            extra_payload=dict(data_dict.get("extra_payload", {})),
        )


@dataclass
class JudgeForMultiResponse:
    index: str
    reviews: List[SingleJudgeResult]

    reorder_map: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        # asdict will cascade into the list of dataclasses automatically
        return asdict(self)

    @classmethod
    def from_dict(cls, data_dict: Dict[str, Any]) -> "JudgeForMultiResponse":
        # Cascade construction of SingleJudgeResult items
        reviews_raw = data_dict.get("reviews", [])
        reviews = [
            r if isinstance(r, SingleJudgeResult) else SingleJudgeResult.from_dict(r)
            for r in reviews_raw
        ]
        return cls(
            index=str(data_dict["index"]),
            reviews=reviews,
            reorder_map=data_dict.get("reorder_map", {}),
        )


@dataclass
class SingleAnswerQuery:
    source: str
    answer_content: str
    extra_data: Dict[str, Any] = field(default_factory=dict)

    valid: bool = False

    evaluation: SingleJudgeResult | None = None

    def to_dict(self) -> Dict[str, Any]:
        # asdict cascades into nested dataclasses (evaluation) automatically
        return asdict(self)
    


    @classmethod
    def from_dict(cls, data_dict: Dict[str, Any]) -> "SingleAnswerQuery":
        eval_raw = data_dict.get("evaluation", None)
        if isinstance(eval_raw, dict):
            evaluation = SingleJudgeResult.from_dict(eval_raw)
        elif isinstance(eval_raw, SingleJudgeResult) or eval_raw is None:
            evaluation = eval_raw
        else:
            # Fallback: unexpected type → keep as None
            evaluation = None

        return cls(
            source=str(data_dict["source"]),
            answer_content=str(data_dict["answer_content"]),
            extra_data=dict(data_dict.get("extra_data", {}) or {}),
            valid=bool(data_dict.get("valid", False)),
            evaluation=evaluation,
        )


@dataclass
class SingleAskedQuestion:
    index: str
    src_dataset_id: str
    question: str
    reference_answer: str
    answers: dict[str, SingleAnswerQuery]


    
    reference_subtask_process: dict[str,dict[str,Any]]|None = None
    already_scored: bool = False

    choices: list[str] | None = None

    def to_readable_str(self):
        result = ""

        result += f"Id: {self.index}, Src Dataset: {self.src_dataset_id}\n"
        result += f"Question: {self.question}\n"
        
        if self.choices:
            result += "Choices:\n"
            for index,item in enumerate(self.choices):
                result += f"\t{index}. {item}\n"
        result += f"Ref Ans: {self.reference_answer}\n"
        return result

    def to_dict(self) -> Dict[str, Any]:
        # cascade to_dict for nested dataclasses
        return {
            "index": self.index,
            "src_dataset_id": self.src_dataset_id,
            "question": self.question,
            "reference_answer": self.reference_answer,
            "reference_subtask_process": self.reference_subtask_process,
            "choices": self.choices,
            "already_scored": self.already_scored,
            "answers": {k: v.to_dict() for k, v in self.answers.items()},
        }

    @classmethod
    def from_dict(cls, data_dict: Dict[str, Any]) -> "SingleAskedQuestion":
        answers_data = data_dict.get("answers", [])
        answers = [
            va if isinstance(va, SingleAnswerQuery) else SingleAnswerQuery.from_dict(va)
            for ka,va in answers_data.items()
        ]

        answers = {a.source: a for a in answers}

        return cls(
            index=str(data_dict["index"]),
            src_dataset_id=str(data_dict["src_dataset_id"]),
            question=str(data_dict["question"]),
            reference_answer=str(data_dict["reference_answer"]),
            answers=answers,
            choices=data_dict.get("choices"),
            reference_subtask_process=data_dict.get("reference_subtask_process"),
        )

    def append_answers(self, answer: SingleAnswerQuery):
        self.answers[answer.source] = answer


import hashlib


def sha2_hex_of_file(file_path, algorithm="sha256", buffer_size=65536):
    """
    Compute the SHA2 hash (hex digest) of a file.

    Args:
        file_path (str): Path to the file.
        algorithm (str): One of 'sha224', 'sha256', 'sha384', 'sha512'.
        buffer_size (int): How many bytes to read per iteration.

    Returns:
        str: The hex digest of the file hash.
    """
    # Select hashing algorithm
    sha2 = getattr(hashlib, algorithm)()

    with open(file_path, "rb") as f:
        while chunk := f.read(buffer_size):
            sha2.update(chunk)

    return sha2.hexdigest()


class AnswerResultProvider:
    def __init__(
        self,
        result_dir: Path | str,
        auto_load: bool = True,
        load_existing_output_path: Path | str | None = None,
        force_redo_evaluate_key: list[str] = [],
        qst_selection_mask: list[str]|None = None
    ) -> None:
        self._result_dir = (
            result_dir if isinstance(result_dir, Path) else Path(result_dir)
        )
        self._all_src_set = set()

        

        if load_existing_output_path is not None:
            self._existing_result_output_file = (
                load_existing_output_path
                if isinstance(load_existing_output_path, Path)
                else Path(load_existing_output_path)
            )
        else:
            self._existing_result_output_file = None

        self.force_redo_evaluate_keys = force_redo_evaluate_key

        assert self._result_dir.is_dir()

        if auto_load:
            self.load_data()

        self.set_qst_selection_mask(selected_qst_ids=qst_selection_mask)
    def set_qst_selection_mask(self,selected_qst_ids:Iterable[str]|None = None):
        if selected_qst_ids is None:
            self._selected_qst_ids = list(self.data.keys())
            return

        self._selected_qst_ids = set([qst_id for qst_id in selected_qst_ids])
    
    def get_qst_selection_mask(self):
        return self._selected_qst_ids

    
    def get_evaluate_qsts(self) -> Iterator[tuple[str, Any]]:
        for qst_id in self._selected_qst_ids:
            yield qst_id, self.data[qst_id]

        



    def load_data(self):

        self._data_dict: dict[str, SingleAskedQuestion] = {}

        if (
            self._existing_result_output_file
            and self._existing_result_output_file.is_file()
        ):
            with self._existing_result_output_file.open() as f:
                payload_data = json.load(f)

            for conv_id, item in payload_data.items():
                self._exist_data[item["index"]] = SingleAskedQuestion.from_dict(
                    data_dict=item
                )

        else:
            self._exist_data = {}

        for json_file in self._result_dir.glob("*.json"):
            with json_file.open() as f:
                json_data = json.load(f)

            answer_name = json_file.name[: -len(".json")]

            self._all_src_set.add(answer_name)

            for qst_key, q_data in json_data.items():
                try:
                    if not isinstance(
                        self._data_dict.get(qst_key), SingleAskedQuestion
                    ):
                        if isinstance(q_data.get("choices"), list):
                            ref_ans = q_data.get("origin_answer", "")

                            if isinstance(ref_ans, int):
                                if ref_ans >= 0 and ref_ans <= len(q_data["choices"]):
                                    final_truth = q_data["choices"][ref_ans]

                                    ref_ans: str = (
                                        f"{final_truth}, or option <{ref_ans}>"
                                    )
                                else:
                                    print(f"Invalid selection truth index {ref_ans}")
                                    ref_ans = ""

                            saq = SingleAskedQuestion(
                                index=qst_key,
                                src_dataset_id=q_data["dataset_id"],
                                question=q_data["question"],
                                reference_answer=ref_ans,
                                answers={},
                                choices=q_data.get("choices"),
                            )
                        else:

                            saq = SingleAskedQuestion(
                                index=qst_key,
                                src_dataset_id=q_data["dataset_id"],
                                question=q_data["question"],
                                reference_answer=q_data.get("origin_answer", ""),
                                answers={},
                            )
                        self._data_dict[qst_key] = saq

                    append_answer = SingleAnswerQuery(
                        source=answer_name,
                        answer_content=q_data["baseline_response"],
                        valid=q_data["response_successed"],
                    )

                    # Existed checker:
                    if (
                        self._exist_data.get(qst_key)
                        and self._exist_data[qst_key].answers.get(answer_name)
                        and answer_name not in self.force_redo_evaluate_keys
                    ):
                        append_answer = self._exist_data[qst_key].answers.get(
                            answer_name
                        )

                    self._data_dict[qst_key].answers[answer_name] = append_answer
                except Exception as ex:
                    print(f"Error in handling {qst_key}:{q_data}")
                    traceback.print_exc()

    def get_ds_set(self) -> set[str]:  # -> set[Any]:
        result = set()

        for qst_key, qst in self.data.items():
            if qst.src_dataset_id:
                result.add(qst.src_dataset_id)

        return result

    def get_intersected_qst_id_set(self):
        missing_set_by_src = self.get_missing_qst_set(count_only=False)

        result = copy.deepcopy(set(self.data.keys()))

        for v in missing_set_by_src.values():
            result = result - v

        return result

    def get_missing_qst_set(
        self, count_only: bool = True
    ) -> dict[str, set[str]] | dict[str, int]:
        result: dict[str, set[str]] = {k: set() for k in self._all_src_set}

        for qst_key, q_data in self._data_dict.items():
            for src in self._all_src_set - set(q_data.answers.keys()):
                result[src].add(qst_key)

        if count_only:
            return {k: len(v) for k, v in result.items()}

        return result

    @property
    def data(self):
        return self._data_dict
