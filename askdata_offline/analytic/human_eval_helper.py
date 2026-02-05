

import json
import traceback
from typing import Any, Callable

import pandas as pd
from ..llm.shared import dsfip

from askdata_offline.classes.judge_result_parser import AnswerResultProvider, Path


class HumanEvaluationHelper:
    def __init__(
        self,
        arp: AnswerResultProvider,
        sampled_qst_ids:list[str],
        save_file_path: str | Path,
        qst_metric_list: list[str] = ["Value","Alignment","Correctness"],
        ans_metric_list: list[str] = ["Accuracy","Truth Reference","Human Acceptance","Hallucination Rate"],
        metric_range:list[float] = [0.0,5.0]
    ) -> None:
        self.arp = arp
        if isinstance(save_file_path, str):
            save_file_path = Path(save_file_path)

        self.save_file_path = save_file_path

        self.sampled_qst_ids: list[str] = sorted(sampled_qst_ids)

        self.qst_metric_list: list[str] = qst_metric_list

        self.ans_metric_list: list[str] = ans_metric_list

        self._qst_metric_data:dict[str,dict[str,float]] = {}
        self._ans_metric_data: dict[str,dict[str,dict[str,float]]] = {}

        self.metric_range:list[float] = metric_range

        self.__dirty = False

    @property
    def dirty(self):
        return self.__dirty

    def set_dirty_flag(self, flag = True):
        self.__dirty = flag

    def to_dict(self) -> dict[str, Any]:
        """Convert this object to a serializable dictionary."""
        return {
            "save_file_path": str(self.save_file_path),
            "sampled_qst_ids": self.sampled_qst_ids,
            "qst_metric_list": self.qst_metric_list,
            "ans_metric_list": self.ans_metric_list,
            "_qst_metric_data": self._qst_metric_data,
            "_ans_metric_data":self._ans_metric_data,
            "metric_range": self.metric_range
        }
    
    def save_to_file(self, file_path: str | Path | None = None) -> None:
        """Save the evaluation data to a JSON file.

        If `file_path` is None, uses the internal `self.save_file_path`.
        """
        # Use provided path or fallback to the internal one
        target_path = Path(file_path) if file_path is not None else self.save_file_path

        # Ensure the parent directory exists
        target_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to dict and save as JSON
        with target_path.open(mode="w") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=4)
    
    def check_metric_val(self,metric_val):
        return metric_val >= self.metric_range[0] and metric_val <= self.metric_range[1]

    def get_input_metric_val(self,pre_content_str:str, input_str:str):
        input_val = None
        while not isinstance(input_val,float):
            try:
                
                print(pre_content_str)
                input_val = float(input(input_str))

                if not self.check_metric_val(input_val):
                    print(f"Cannot accept value {input_val}, not in range {self.metric_range}")
                    input_val = None
            except Exception as ex:
                traceback.print_exc() 
        return input_val
    def interaction_input(self, gather_ds_info:Callable[[str],str] = lambda dsid:dsid):
        
        try:
            count = len(self.sampled_qst_ids)
            for qst_id in self.sampled_qst_ids:
                qst_obj = self.arp.data[qst_id]
                print(f"Current progress: {self.sampled_qst_ids.index(qst_id)+1}/{count}, on dataset {qst_obj.src_dataset_id}")

                dataset_info = gather_ds_info(qst_obj.src_dataset_id)
                if qst_id not in self._qst_metric_data:
                    self._qst_metric_data[qst_id] = {}
                for qst_metric in self.qst_metric_list:
                    if self._qst_metric_data[qst_id].get(qst_metric) is not None:
                        continue

                    input_val = self.get_input_metric_val(pre_content_str=f"DS Info:{dataset_info}\n{qst_obj.to_readable_str()}",
                                                              input_str=f"Please enter {qst_metric} for qst {qst_id}:")

                    
                        
                    self._qst_metric_data[qst_id][qst_metric] = input_val
                    self.set_dirty_flag()
                
                if qst_id not in self._ans_metric_data:
                    self._ans_metric_data[qst_id] = {}
                    
                for ans_source in self.arp.data[qst_id].answers.keys():

                    
                    metric_dict = self._ans_metric_data.get(qst_id,{}).get(ans_source,{})

                    ans_obj = qst_obj.answers.get(ans_source)

                    assert ans_obj is not None

                    for metric_name in self.ans_metric_list:
                        if metric_dict.get(metric_name) is not None:
                            continue

                        input_val = self.get_input_metric_val(pre_content_str=f"*DS Info:{dataset_info}\n{qst_obj.to_readable_str()}\n*Ans from {ans_obj.source}, Valid {ans_obj.valid}:\n*{ans_obj.answer_content}",
                      input_str=f"Please enter {metric_name} for ans {ans_source}:")

                        
                        metric_dict[metric_name] = input_val
                        self._ans_metric_data[qst_id][ans_source] = metric_dict
                        self.set_dirty_flag()
                    

        except KeyboardInterrupt:
            print(f"Keyboard stop detected.")
        except Exception as ex:
            traceback.print_exc()
        
        if self.dirty:
            self.save_to_file()
    
    def get_qst_metric_df(self):
        df = pd.DataFrame.from_dict(self._qst_metric_data, orient="index")
        df.index.name = "Qst_id"

        return df
    
    def get_ans_metric_df(self):
        flat_data = {
            (task, sub): metrics
            for task, subs in self._ans_metric_data.items()
            for sub, metrics in subs.items()
        }
        df = pd.DataFrame.from_dict(flat_data, orient="index")
        df.index = pd.MultiIndex.from_tuples(df.index, names=["Qst_id", "source"])
        return df

    @classmethod
    def from_dict(cls, data: dict[str, Any], arp: 'AnswerResultProvider') -> "HumanEvaluationHelper":
        """Reconstruct an instance from a dictionary."""
        obj = cls(
            arp=arp,
            sampled_qst_ids= data.get("sampled_qst_ids", []),
            save_file_path=data.get("save_file_path", ""),
            qst_metric_list=data.get("qst_metric_list", ["Value", "Alignment", "Correctness"]),
            ans_metric_list=data.get("ans_metric_list", ["Accuracy", "Truth Reference", "Human Acceptance", "Hallucination Rate"]),
            metric_range = data.get("metric_range",[0.0,5.0])
        )
        obj._ans_metric_data = data.get("_ans_metric_data",{})
        obj._qst_metric_data = data.get("_qst_metric_data",{})
        return obj
    