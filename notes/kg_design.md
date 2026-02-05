# Types (5 nodes)

* **Collection** — a dataset/table context.
* **File** — physical files inside a collection.
* **Concept** — categories/dimensions/metrics (e.g., `City`, `Year`, `Month`, `Precipitation`, `Numeric`).
* **Instance** — members of a Concept’s domain (e.g., `Montreal` ∈ `City`, `2024` ∈ `Year`, `Jan` ∈ `Month`).
* **Property** — a statement/bridge: ties a Concept to an Instance **in some context** (often a Collection), and carries qualifiers.

# Core relations

* `Collection —includes_file→ File`
* `Collection —has_property→ Property`  *(scopes the statement to this dataset; optional if global)*
* `Property —of_concept→ Concept`
* `Property —has_instance→ Instance`
* Optional:

  * `Property —from_file→ File` (provenance)
  * `Property —qualifies→ Property` (chained qualifiers)
  * `Concept —narrower_than→ Concept` (taxonomy)
  * `Instance —member_of→ Concept` (global typing, independent of a Property)

# How this models your cases

* **Categorical/time**:
  `P_city: (of_concept=City, has_instance=Montreal)`; `P_year: (Year, 2024)`; coverage months: many `Property( Month, Jan/Feb/… )`.
  Attach `P_*` to `Collection` via `has_property`.
* **Numeric/metric**:
  Use a **Property** that has `of_concept=Precipitation` (or `Numeric`), and **no instance** (since numbers are not enumerated).
  Put qualifiers on the **Property**: `col_name="rain_mm"`, `dtype="float"`, `unit="mm"`.
  If you want units as reusable nodes, add another property: `P_unit: (of_concept=Unit, has_instance=mm)` and let `P_metric —qualifies→ P_unit`.

# Montreal rainfall 2024 (example)

* Concepts: `City`, `Year`, `Month`, `Precipitation`, `Unit`
* Instances: `Montreal`, `2024`, `Jan..Dec`, `mm`
* Properties (scoped to the collection):

  * `P_city: (City, Montreal)`
  * `P_year: (Year, 2024)`
  * `P_cover_Jan..Dec: (Month, Jan..Dec)`
  * `P_precip: (Precipitation, —)` with qualifiers `{col_name="rain_mm", unit="mm", dtype="float"}`
* Edges:

  * `Collection —has_property→ P_city/year/cover_*/precip`
  * `P_city —of_concept→ City`; `P_city —has_instance→ Montreal`
  * `P_year —of_concept→ Year`; `P_year —has_instance→ 2024`
  * `P_cover_M —of_concept→ Month`; `P_cover_M —has_instance→ Jan..Dec`
  * `P_precip —of_concept→ Precipitation`
  * Qualifier as node (optional): `P_precip —qualifies→ P_unit`, `P_unit —of_concept→ Unit`, `P_unit —has_instance→ mm`

Add **New York**: reuse Concepts/Instances; create new Property nodes and attach them to the new Collection.

# DGL edge types (heterograph)

* `('Collection','has_property','Property')`
* `('Property','of_concept','Concept')`
* `('Property','has_instance','Instance')`
* `('Collection','includes_file','File')`
* optional `('Property','from_file','File')`, `('Property','qualifies','Property')`

Map string qualifiers (`col_name`, `unit`, `dtype`) to **int IDs** via your keyword provider and store as `torch.int64` edge/node data.

# SQL sketch (fits your generic SQL backend)

**Nodes** (`node_type ∈ {Collection, File, Concept, Instance, Property}`):

```
node(node_id PK, node_type TEXT, entity_id TEXT, UNIQUE(node_type, entity_id))
```

**Edges** (`rel_type ∈ {has_property, of_concept, has_instance, includes_file, qualifies, from_file}`):

```
edge(edge_id PK, src_nid INT, rel_type TEXT, dst_nid INT)
```

**Property qualifiers** (key–value bag on Property nodes):

```
prop_attr(property_node_id INT FK->node,
         key TEXT, val TEXT,
         PRIMARY KEY (property_node_id, key))
```

Indexes: `edge(rel_type,src_nid)`, `edge(rel_type,dst_nid)`, `node UNIQUE(node_type,entity_id)`.

# When to skip the Property node

If a concept–instance link is **global and unconditional** (e.g., “Montreal is a City”), keep a direct `Instance —member_of→ Concept`. Reserve **Property** for **contextual statements** (per Collection), or when you need qualifiers/provenance/versioning.

---

| Edge Type       | From       | To       | Meaning                       |
| --------------- | ---------- | -------- | ----------------------------- |
| `has_property`  | Collection | Property | Declares a column/field       |
| `includes_file` | Collection | File     | Links dataset to source files |
| `of_concept`    | Property   | Concept  | Semantic type                 |
| `has_instance`  | Property   | Instance | Assigned value                |
| `qualifies`     | Property   | Property | Qualifier chain               |
| `from_file`     | Property   | File     | Provenance                    |
| `narrower_than` | Concept    | Concept  | Taxonomy             NOT USED |
| `member_of`     | Instance   | Concept  | Global typing                 |
