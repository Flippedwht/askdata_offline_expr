import json
import re
import hashlib

    
def get_file_description(dataset,fname):    
    description = f"""
        The file {fname} is one of file in {dataset.get("titleEn","")} file.
        The dataset introduction is {dataset.get("introductionEn","")}.
    """
    return description
