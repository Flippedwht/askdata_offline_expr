'''
Author: wangpengyao wangpengyao@cnic.cn
Date: 2025-02-17 14:15:22
LastEditors: wangpengyao wangpengyao@cnic.cn
LastEditTime: 2025-03-20 11:17:54
FilePath: /sciencedb-fastapi/fastapi-sdb-rag/retriver/qdrantTranslator.py
Description: 文件描述
'''
from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
    Visitor,
)
from datetime import datetime

if TYPE_CHECKING:
    from qdrant_client.http import models as rest


class QdrantTranslator(Visitor):
    """Translate `Qdrant` internal query language elements to valid filters."""

    allowed_operators = (
        Operator.AND,
        Operator.OR,
        Operator.NOT,
    )
    """Subset of allowed logical operators."""

    allowed_comparators = (
        Comparator.EQ,
        Comparator.LT,
        Comparator.LTE,
        Comparator.GT,
        Comparator.GTE,
        Comparator.LIKE,
    )
    """Subset of allowed logical comparators."""

    def __init__(self, metadata_key: str):
        self.metadata_key = metadata_key

    def visit_operation(self, operation: Operation) -> rest.Filter:
        try:
            from qdrant_client.http import models as rest
        except ImportError as e:
            raise ImportError(
                "Cannot import qdrant_client. Please install with `pip install "
                "qdrant-client`."
            ) from e

        args = [arg.accept(self) for arg in operation.arguments]
        operator = {
            Operator.AND: "must",
            Operator.OR: "should",
            Operator.NOT: "must_not",
        }[operation.operator]
        return rest.Filter(**{operator: args})

    def visit_comparison(self, comparison: Comparison) -> rest.FieldCondition:


        try:
            from qdrant_client.http import models as rest
        except ImportError as e:
            raise ImportError(
                "Cannot import qdrant_client. Please install with `pip install "
                "qdrant-client`."
            ) from e

        self._validate_func(comparison.comparator)
        attribute = self.metadata_key + "." + comparison.attribute

        if comparison.attribute == "dataSetPublishDate" and isinstance(comparison.value, dict):
            date_str = comparison.value.get("date", "")
            comparison.value = int(datetime.strptime(date_str, "%Y-%m-%d").timestamp())

        if comparison.comparator == Comparator.EQ:
            
            return rest.FieldCondition(
                key=attribute, match=rest.MatchValue(value=comparison.value)
            )
        
        if comparison.comparator == Comparator.LIKE:
            if comparison.value.startswith("%") and comparison.value.endswith("%"):
                text = comparison.value[1:-1]
                return rest.FieldCondition(
                    key=attribute, match=rest.MatchText(text=text)
                )
            return rest.FieldCondition(
                key=attribute, match=rest.MatchText(text=comparison.value)
            )
        
        kwargs = {comparison.comparator.value: comparison.value}
        return rest.FieldCondition(key=attribute, range=rest.Range(**kwargs))

    def visit_structured_query(
        self, structured_query: StructuredQuery
    ) -> Tuple[str, dict]:
        try:
            from qdrant_client.http import models as rest
        except ImportError as e:
            raise ImportError(
                "Cannot import qdrant_client. Please install with `pip install "
                "qdrant-client`."
            ) from e

        if structured_query.filter is None:
            kwargs = {}
        else:
            filter = structured_query.filter.accept(self)
            if isinstance(filter, rest.FieldCondition):
                filter = rest.Filter(must=[filter])
            kwargs = {"filter": filter}
        return structured_query.query, kwargs
        
    def translate(self, query_filter) -> dict:
        """
        将 StructuredQuery.filter 转换为 Qdrant API 可识别的 dict 结构。
        """
        try:
            from qdrant_client.http.models import Filter as QdrantFilter
        except ImportError as e:
            raise ImportError(
                "Cannot import qdrant_client. Please install with `pip install qdrant-client`."
            ) from e

        if query_filter is None:
            return {}

        qdrant_filter: QdrantFilter = query_filter.accept(self)
        # 如果是 FieldCondition 也包装成 Filter
        if not isinstance(qdrant_filter, QdrantFilter):
            from qdrant_client.http.models import Filter
            qdrant_filter = Filter(must=[qdrant_filter])

        # 转换为 dict
        return qdrant_filter.model_dump()
