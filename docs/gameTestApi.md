# `window.__gameTestApi.getState()` Interface

Each browser game exposes a deterministic gray-box testing API:

```javascript
window.__gameTestApi.getState()
```

The Python runner calls this API before and after each action.

## Common Fields

| Field | Type | Meaning |
|---|---|---|
| `game` | string | Game identifier: `maze`, `tile2048`, or `match3`. |
| `mutant` | string | Current mutant identifier. |
| `seed` | number | Deterministic session seed. |
| `status` | string | Current game status, usually `playing`, `won`, or `lost`. |
| `score` | number | Current score. |
| `objects` | array | Object nodes used for graph construction. |
| `relations` | array | Typed object relations used as graph edges. |
| `validActions` | array | Actions executable by the runner. |
| `lastEvent` | string | Most recent semantic event. |
| `lastActionValid` | boolean | Whether the previous action was valid. |
| `lastInvalidChangedState` | boolean | Whether an invalid action changed state. |
| `actionCount` | number | Number of game actions executed. |
| `coverage` | array | Custom JavaScript coverage markers reached by the session. |

## Object Node Format

Objects normally include:

```json
{
  "id": "door_1",
  "type": "door",
  "row": 3,
  "col": 3,
  "visible": true,
  "state": "locked",
  "clickable": false
}
```

## Relation Format

Relations normally include:

```json
{
  "source": "key_1",
  "relation": "unlocks",
  "target": "door_1"
}
```

Common relation types are `adjacent_to`, `unlocks`, `blocks`, `mergeable_with` and `same_symbol_as`.

## Action Schema

Keyboard movement:

```json
{ "action": "press_key", "parameter": "ArrowRight" }
```

Restart:

```json
{ "action": "click", "target": "restart" }
```

Match-3 swap:

```json
{
  "action": "swap",
  "from": { "row": 0, "col": 0 },
  "to": { "row": 0, "col": 1 }
}
```

