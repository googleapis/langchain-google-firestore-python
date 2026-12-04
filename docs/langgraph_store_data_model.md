# How `FirestoreStore` stores LangGraph items

`FirestoreStore` implements LangGraph's `BaseStore` on Firestore in Native
mode. A store holds items, which are JSON values addressed by a namespace and
a key, and can search them by namespace, by a filter on their fields, and by
meaning. This page describes the documents the store writes, the Firestore
calls behind each method, and what to know before relying on it.

## Layout

```text
{collection}/                          default: LangGraphStore
  $users$u1!profile                    one document per item
{collection}Vectors/                   only when the store has an index
  $users$u1!profile!0000               one document per embedded text
```

## Document IDs

An item's document ID is its namespace and key:

```text
$users$u1!profile      namespace ("users", "u1"), key "profile"
```

Each label is preceded by `$`, and the key by `!`. Labels and keys are
percent-encoded (`urllib.parse.quote(value, safe="")`), which leaves no
character below `%`. So `!`, `#` and `$` in an ID are always separators, and
they sort before every character of a label.

Sorted by ID, the items of a namespace come first, then the namespaces below
it, and nothing else falls in between:

```text
$a!k1            ("a",)
$a!k2            ("a",)
$a$b!k1          ("a", "b")
$a$b$c!k1        ("a", "b", "c")
$a%20b!k1        ("a b",)
$ab!k1           ("ab",)
```

A namespace and everything under it is therefore one ID range, `["$a!",
"$a%")` for `("a",)`. This is what makes the store work without indexes:

- `get`, `put` and `delete` address one document.
- `search` reads an ID range.
- `list_namespaces` walks the IDs and jumps from one namespace to the next.

Two limits follow from Firestore's 1,500 byte limit on document IDs:

- A key whose ID would pass 1,400 bytes is replaced by `#` and its SHA-256.
  The key itself is stored in the document, so nothing changes for the caller.
- A namespace that encodes to more than 1,200 bytes is rejected with
  `InvalidNamespaceError`.

## Documents

| Document | Fields |
|---|---|
| Item | `namespace` (array of labels), `key`, `value` (map) or `value_json` (string), `updated_at`, `vector_count`, `vector_version` (when it has vectors), `ttl_minutes` and `expires_at` (when it has a TTL) |
| Vector | `item` (the item's document ID), `namespace_path` (the item's ID up to and including `!`), `field` (which indexed path the text came from), `version`, `embedding` (vector), `expires_at` (when the item has a TTL) |

### Values

A value is stored as a Firestore map in `value`, so items are ordinary
documents: they can be read in the console and queried by other programs.

Firestore cannot hold every JSON value as a map. It has no array directly
inside an array, no empty map key, no map key of the form `__name__`, no
integer beyond 64 bits, and at most 20 levels of nesting. A value with any of
these is stored as a JSON string in `value_json` instead, and reads return the
same value either way.

An item must fit in one document, which is 1 MiB. A larger value is rejected
by Firestore.

### Timestamps

`created_at` is the creation time Firestore records for the document. An
overwrite keeps it; deleting an item and putting it again resets it.
`updated_at` is a server timestamp written by each `put`. It has millisecond
precision.

## Firestore calls per method

| Method | Calls |
|---|---|
| `get` | One batch get. All the gets of a `batch` share it. |
| `put` | One commit: the item's vector documents, if any, then the item document. All the puts of a `batch` share commits of up to 500 writes. A store with an index also runs one key-only query per item, for vectors left over from an earlier put. |
| `delete` | Same as `put`: the item is deleted in the commit, and its vectors are found by the same key-only query. |
| `search` without `filter` | One query on the ID range, with the offset and limit applied by Firestore. A store that omits expired items reads pages instead, as with a filter. |
| `search` with `filter` | Queries on the ID range, 100 items per page. The filter is applied to the items read, until `limit` items pass it. |
| `search` with `query` | One nearest-neighbour query on the vector collection, then one batch get for the items it points to. Repeated with more neighbours when the filter drops too many. |
| `list_namespaces` | Key-range queries of 50 items that return only `namespace` and `expires_at`. After each page the scan jumps past the last namespace, so the cost follows the number of namespaces, not the number of items. |
| `sweep_ttl` | One query per collection on `expires_at`, then commits that delete what they return. |

Within one `batch`, reads see the store as it was before the batch. Writes are
applied after the reads, and the last write of an item wins.

## Search

A namespace prefix matches whole labels: `("a",)` matches `("a",)` and
`("a", "b")`, not `("ab",)`. The empty prefix matches everything.

Without a `query`, results are ordered by document ID: by namespace, then by
key. The official Postgres store orders by `updated_at` instead. Firestore
cannot do that for a namespace prefix without a composite index.

### Filters

Filters are evaluated by the store on the items it reads, not by Firestore, so
they need no index and the cost of a filtered search grows with the number of
items under the prefix.

- A plain value is an equality test. A map matches a map that contains it, a
  list matches a list of the same length item by item, and a missing field
  equals `None`.
- `$eq` and `$ne` compare with `==` and `!=`. `$ne` matches a missing field.
- `$gt`, `$gte`, `$lt` and `$lte` compare a number with a number or a string
  with a string. A missing field, or a value of another type, matches no range.
- Any other operator raises `ValueError`.

### Semantic search

A store created with `index={"dims": ..., "embed": ..., "fields": [...]}`
embeds the text at each indexed path of an item and stores one vector document
per text. `put(..., index=[...])` replaces the paths for one item, and
`put(..., index=False)` stores it without vectors.

`search(prefix, query=...)` embeds the query and asks Firestore for the
nearest vectors whose `namespace_path` lies in the prefix's range. An item is
scored by its nearest vector, and the score is the cosine similarity
(`1 - distance`). Items without vectors are not returned.

An item document names the `version` of its vectors. A vector whose version
differs, or whose item is gone, is ignored. This is how vectors written by an
interrupted or concurrent `put` never surface. The next `put` or `delete` of
the item removes them.

Limits that come from Firestore:

- Vectors have at most 2,048 dimensions. A larger `dims` is rejected when the
  store is created.
- A nearest-neighbour query returns at most 1,000 vectors. A search with a
  filter that passes fewer than `limit` of the 1,000 nearest comes back short.
- Only cosine distance is used.

The nearest-neighbour query needs a vector index on the vector collection,
with `namespace_path` in front of the vector field. For 768 dimensions:

```sh
gcloud firestore indexes composite create \
  --collection-group=LangGraphStoreVectors \
  --query-scope=COLLECTION \
  --field-config=field-path=namespace_path,order=ASCENDING \
  --field-config=field-path=embedding,vector-config='{"dimension":"768","flat": "{}"}'
```

One index serves every namespace prefix, including the empty one.

## Listing namespaces

`list_namespaces` returns the namespaces that hold at least one item, ordered
by document ID. For labels made of ASCII letters, digits, `-`, `_` and `~`
that is the same order as sorting the tuples.

`prefix` and `suffix` match whole labels, and `*` matches any one label. The
conditions are applied to the full namespace, and `max_depth` shortens the
result afterwards. A prefix narrows the ID range that is read, up to its first
`*`.

## Expiry

`FirestoreStore` supports TTLs. `put(..., ttl=minutes)`, or `default_ttl` in
the store's `ttl` configuration, writes `ttl_minutes` and `expires_at` on the
item and `expires_at` on its vectors. A `put` without a TTL clears them.

- Reading an item with `get` or `search` pushes its expiry back by
  `ttl_minutes`. `refresh_ttl=False`, or `refresh_on_read: False` in the
  configuration, turns that off. The refresh is one more commit per read.
- An expired item is still returned until it is deleted, unless the store is
  created with `ttl={"omit_expired": True}`.
- Nothing deletes expired items by default. Either add a Firestore TTL policy
  on `expires_at` for both collections, which deletes expired documents within
  about a day:

  ```sh
  gcloud firestore fields ttls update expires_at \
    --collection-group=LangGraphStore --enable-ttl
  gcloud firestore fields ttls update expires_at \
    --collection-group=LangGraphStoreVectors --enable-ttl
  ```

  or call `sweep_ttl()`, which deletes them at once and returns how many items
  it deleted.

`sweep_interval_minutes` is not used. The store starts no background thread.

## Clients

- `client=` only: synchronous methods use it, and asynchronous methods run on
  it in a worker thread.
- `async_client=` only: asynchronous methods use it, and synchronous methods
  raise `RuntimeError`.
- Both: each kind of method uses its own client.
- Neither: default clients are created on first use.

## Costs to know about

- A filtered search reads every item under the prefix until enough pass.
- On Standard edition every field of `value` gets Firestore's automatic
  single-field indexes, which the store never uses. An index exemption on
  `value` and `value_json` avoids that write cost.
- `put` and `delete` on a store with an index run one extra key-only query per
  item.
- Reading an item that has a TTL writes its new expiry.

## What is not implemented

- Ordering search results by `updated_at`.
- Distance measures other than cosine.
- Items larger than one document.
- A background TTL sweeper.
