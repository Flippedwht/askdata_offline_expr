

import datetime

def deal_metadata(metadata: dict, introduction_trin_len:int = 16000) -> dict:
    # keys_to_keep = ["title", "keywords", "authors", "introduction",'cstr','count']
    # filtered_data = {key: metadata[key] for key in keys_to_keep if key in metadata}
    filtered_data ={}

    filtered_data["title"] = (
        metadata.get("titleEn")
        or metadata.get("titleZh")
        or ""
    )

    introduction = (
        metadata.get("introductionEn")
        or metadata.get("introductionZh")
        or ""
    )
    filtered_data["introduction"] = introduction[:introduction_trin_len]

    keywords = (
        metadata.get("keywords")
        or metadata.get("keywordEn")
        or metadata.get("keywordZh")
        or []
    )
    filtered_data["keywords"] = keywords

    filtered_data["version"] = metadata.get("version", "V1")
    filtered_data["count"] = metadata.get("count",0)

    cstr = metadata.get("cstr","")
    doi = metadata.get("doi","")
    if doi:
        filtered_data["url"] = f"https://doi.org/{doi}"
    if cstr:
        filtered_data["url"] = f"https://cstr.cn/{cstr}"

    publishTime = metadata.get("dataSetPublishDate",0.0)
    date_str = ""
    if publishTime:
        try:
            if isinstance(publishTime, (int, float)):
                date_str = datetime.datetime.fromtimestamp(publishTime).strftime("%Y-%m-%d %H:%M:%S")
            elif isinstance(publishTime, str):
                date_str = datetime.datetime.fromisoformat(publishTime.replace("T", " ").replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            date_str = ""
    filtered_data["dataSetPublishDate"] = date_str

    return filtered_data



global gb_code_map


gb_code_map = {}


def map_gb_code_to_oa_subject(gb_code:int):

    if len(gb_code_map) == 0:
        import pandas as pd
        gb_code_map.clear()
        src_data_df = pd.read_excel("data/database/GB2OpenAlex_taxnomy.xlsx",index_col="GB一级学科代码")

        for index,row in src_data_df.iterrows():
            gb_code_map[index] = row["OpenAlex学科名称"]
    

    return gb_code_map.get(gb_code)





