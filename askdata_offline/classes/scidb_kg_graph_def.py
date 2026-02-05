# --- enums (same as provided) ---
from enum import IntEnum


class NodeType(IntEnum):
    COLLECTION = 0
    FILE = 1
    CONCEPT = 2
    INSTANCE = 3
    PROPERTY = 4

class EdgeType(IntEnum):
    HAS_PROPERTY = 0
    OF_CONCEPT = 1
    HAS_INSTANCE = 2
    INCLUDES_FILE = 3
    FROM_FILE = 4
    QUALIFIES = 5
    MEMBER_OF = 6
    NARROWER_THAN = 7


EdgeTypeValidateDict = {
    # Collection relations
    EdgeType.HAS_PROPERTY.value: {
        (NodeType.COLLECTION.value, NodeType.PROPERTY.value)
    },
    EdgeType.INCLUDES_FILE.value: {
        (NodeType.COLLECTION.value, NodeType.FILE.value)
    },

    # Property relations
    EdgeType.OF_CONCEPT.value: {
        (NodeType.PROPERTY.value, NodeType.CONCEPT.value)
    },
    EdgeType.HAS_INSTANCE.value: {
        (NodeType.PROPERTY.value, NodeType.INSTANCE.value)
    },
    EdgeType.QUALIFIES.value: {
        (NodeType.PROPERTY.value, NodeType.PROPERTY.value)
    },
    EdgeType.FROM_FILE.value: {
        (NodeType.PROPERTY.value, NodeType.FILE.value)
    },

    # Global typing / taxonomy
    EdgeType.MEMBER_OF.value: {
        (NodeType.INSTANCE.value, NodeType.CONCEPT.value)
    },
    EdgeType.NARROWER_THAN.value: {
        (NodeType.CONCEPT.value, NodeType.CONCEPT.value)
    },
}