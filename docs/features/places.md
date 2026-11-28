# Places

Milestone: M4. Decision record: [ADR 0006](../adr/0006-location-plugins.md).

Most old photos have no GPS, but many were taken at the same event as one that has it. memento proposes locations
from the strongest evidence available, and the user confirms them by event, not photo by photo.

## Sources, strongest first

1. **Existing GPS** in EXIF or in the video metadata: kept as is.
2. **Siblings of the same event.** Assets without GPS take the location of GPS-tagged assets from the same event
   (same source or camera, within a few hours). The proposal shows the distance and the time gap to the nearest
   tagged photo.
3. **GPX tracks.** Importing a track (GPS logger, phone, sports watch) matches each photo by time, after the camera
   clock offset is fixed.
4. **Clues in the picture.** When nothing else helps, an optional service reads signs, buildings and landscape and
   proposes a place (below).
5. **Manual placement.** Select a group on the timeline, drop it on the map, or pick a saved place ("Home",
   "Grandparents' house").

The map uses OpenStreetMap tiles through Leaflet. Turning names into coordinates and back (Nominatim) is optional and
off by default, because it sends the location to a third party.

## Places from what the picture shows

When there is no GPS, no sibling, no track and no hint, the picture itself still carries clues: signs and shop names,
architecture, vegetation, the format of a licence plate, the weather. Optional services can read those clues and
propose a place. Their answer is a candidate like any other, with a confidence and the clues behind it.

| Service | What it answers | Free use | Limits |
| --- | --- | --- | --- |
| [Gemini API](https://ai.google.dev/gemini-api/terms) (Google AI Studio key) | Country, region, city, approximate coordinates, confidence and the clues used, as JSON that follows a schema | Free quota with rate limits | An estimate, not a fix; it can be confidently wrong |
| [Cloud Vision](https://cloud.google.com/vision/pricing), landmark detection | Name and coordinates of a known landmark | First 1,000 units each month, then $1.50 per 1,000 | Famous places only; nothing for an ordinary street |

Prices and terms as checked in November 2026.

### Sending as few photos as possible

A trip of 400 photos does not need 400 calls. memento sends a few representatives and spreads their answer:

1. **Split events into scenes.** An event is cut again where the time gap is long (30 minutes by default) or the
   pictures stop looking alike (distance between perceptual hashes), because one afternoon can cover several places.
2. **Pick the most telling picture of each scene.** Sharp (variance of the Laplacian), wide rather than close-up, with
   few and small faces, and not a near-duplicate of one already sent. Photos where faces fill most of the frame are
   never picked: they show little of the place and expose the most. An optional local image model (CLIP) can add a
   score for "street, building, sign, landscape" against "indoor, portrait, food".
3. **Ask the general service first.** The Gemini answer says whether a known landmark is visible; only then is the
   landmark service called, for precise coordinates.
4. **Escalate only when unsure.** If the confidence is low, the next-best picture of the same scene is sent, up to a
   limit (3 per scene by default).
5. **Spread the answer.** Every photo in the scene gets the place as a candidate; its confidence drops with the time
   gap to the photo that was sent.

Before a run, memento shows the plan: how many scenes, how many calls to each service, and how much of the monthly
free quota they use. Answers are cached by content hash together with the service, the model and the prompt version,
so a picture is never sent twice and a later run with a better model can be compared with the earlier one.

### What leaves the machine

- Nothing, unless the user enables a service and enters their own key. Keys live in the system keychain (`keyring`),
  never in the database or in an export.
- Faces are blurred locally before upload, on by default, using a small face detector (OpenCV YuNet) on the CPU.
  Blurring licence plates is a separate option, off by default because the plate format is a clue to the country.
- The copy that is sent is resized (1,024 px on the long side) and re-encoded without metadata: no EXIF, no file
  name, no dates.
- Events or tags marked "never send" are skipped.
- The service's data terms are shown when it is enabled. For Gemini they depend on the account and the region: on
  the unpaid tier Google may use what is sent to improve its products, human reviewers may read it, and Google
  advises against sending personal information; in the EEA, Switzerland and the UK the paid-tier data terms also
  cover the unpaid quota.

## Plugins

Each kind of help is a capability, and any number of plugins can provide the same capability:

| Capability | Input → output | First plugins |
| --- | --- | --- |
| `geolocate` | image → place estimate | `gemini`; later an offline model (GeoCLIP, StreetCLIP), coarser but private |
| `landmark` | image → named place with coordinates | `gcv-landmark` |
| `reverse_geocode` | coordinates → place name | `nominatim` |
| `faces` | image → face boxes | `yunet` (local), used for blurring and for picking representatives |

A plugin is a Python class that declares its capabilities, whether it runs locally or remotely, what it sends, its
cost and quota, and the settings it needs. Plugins register through Python entry points (group `memento.plugins`),
so a new service can ship as its own package (`pip install memento-plugin-…`) with no change to memento. Every
`geolocate` and `landmark` plugin returns the same record:

```json
{"lat": 36.72, "lon": -4.42, "radius_m": 2000,
 "country": "ES", "region": "Andalucía", "city": "Málaga", "place": null,
 "confidence": 0.7,
 "clues": ["street sign in Spanish", "Andalusian architecture"],
 "provider": "gemini", "model": "<model id>", "prompt_version": 3}
```

For each capability the user orders the plugins: the first one that answers wins, or several are asked and compared.
When two services agree within the stated radius the confidence goes up; when they disagree, the scene is flagged
for the user instead of picking one.
