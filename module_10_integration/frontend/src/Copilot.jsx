import { useEffect, useMemo, useRef, useState } from "react";
import {
  CircleMarker,
  MapContainer,
  Polyline,
  Popup,
  TileLayer,
  Tooltip,
  useMap,
} from "react-leaflet";

const API = import.meta.env.VITE_COPILOT_API || "http://localhost:8001";

async function call(path, body) {
  const response = await fetch(`${API}${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || `HTTP ${response.status}`);
  }

  return response.json();
}

const KIND_LABEL = {
  question: "Clarifying question",
  confirm: "Needs confirmation",
  done: "Done",
  blocked: "Blocked by safety policy",
  deferred: "Deferred",
  refused: "Not supported",
  failed: "Failed",
  answer: "Answer",
};

const EXAMPLES = [
  "Take me to a charging station near my next appointment, and tell them I may be late",
  "I'm tired",
  "I'm running late",
  "Turn on parking assist",
  "I need tea",
  "Take me to my next meeting and find a charger on the way",
  "Take me to Cuttack",
  "Change my destination to Bhubaneswar",
  "I'm feeling hot",
  "Message Rahul that I will be late",
  "Open the windows",
  "Give me a seat massage",
];

/*
 * MapContainer does not react to changes in its initial `center` prop.
 * This component explicitly moves/zooms the map when the vehicle or
 * destination changes.
 */
function MapViewport({ center, route, routeSignature, suggestionPoints = [], waypointPoints = [], waypointSignature = "" }) {
  const map = useMap();

  useEffect(() => {
    // Fit the complete route, including intermediate stops, whenever the
    // backend supplies a new route. Invalidate size first for flex layouts.
    map.invalidateSize();

    if (route.length > 1) {
      // When a contextual suggestion appears during an active trip, frame
      // both the current route and the nearest suggested POI.
      map.fitBounds(
        [...route, ...suggestionPoints, ...waypointPoints],
        {
          padding: [48, 48],
          maxZoom: 14,
          animate: true,
        },
      );
    } else if (suggestionPoints.length > 0) {
      map.fitBounds(
        [...(center ? [center] : []), ...suggestionPoints],
        { padding: [42, 42], maxZoom: 13, animate: true },
      );
    } else if (center) {
      map.setView(center, 12, { animate: true });
    }
  }, [
    map,
    center?.[0],
    center?.[1],
    routeSignature,
    waypointSignature,
    waypointPoints.map((point) => point.join(",")).join("|"),
    suggestionPoints.length,
    suggestionPoints.map((point) => point.join(",")).join("|"),
  ]);

  return null;
}

function WorldMap({ world, snapshot, selectedStart, selectedDestination, mapContext }) {
  if (!world) {
    return <div className="map placeholder">Loading map…</div>;
  }

  const locations = world.locations || {};
  const navigation = snapshot?.navigation || {};
  const vehicle = snapshot?.vehicle || {};

  // Backend geometry uses [longitude, latitude]; Leaflet expects [latitude, longitude].
  const toLatLng = (coordinates) => [coordinates[1], coordinates[0]];

  // Prefer the route's node path and map each node to its real simulator
  // coordinate. Fall back to GeoJSON geometry if a path is not supplied.
  const routePath = navigation?.route?.path || [];
  const route = routePath.length > 1
    ? routePath
        .map((node) => locations[node]?.coords)
        .filter(Boolean)
        .map(toLatLng)
    : navigation?.route?.geometry?.coordinates?.map(toLatLng) || [];

  // Include every intermediate node in the signature so changing a waypoint
  // (for example, adding Chandaka) always refits the map.
  const routeSignature = routePath.join(">");

  // Render confirmed stops from navigation.waypoints directly. A waypoint
  // can already lie on the shortest path, so the route geometry may be
  // identical before and after confirmation even though it is now a stop.
  const confirmedWaypoints = (navigation.waypoints || [])
    .map((node) => ({ node, coords: locations[node]?.coords }))
    .filter((item) => item.coords);
  const waypointPoints = confirmedWaypoints.map((item) => toLatLng(item.coords));
  const waypointSignature = confirmedWaypoints.map((item) => item.node).join(">");

  const currentLocation = locations[vehicle.location]?.coords;
  const startLocation = selectedStart || vehicle.location;
  const destinationLocation =
    selectedDestination || navigation.destination || null;

  const startCoordinates = locations[startLocation]?.coords;
  const destinationCoordinates = locations[destinationLocation]?.coords;

  const center = currentLocation
    ? toLatLng(currentLocation)
    : startCoordinates
      ? toLatLng(startCoordinates)
      : [20.32, 85.83];

  const relevantPois = (world.pois || [])
    .filter((poi) => mapContext?.categories?.includes(poi.category))
    .map((poi) => ({
      ...poi,
      distanceKm: distanceKm(
        locations[vehicle.location]?.coords,
        locations[poi.node]?.coords,
      ),
    }))
    .sort((a, b) => a.distanceKm - b.distanceKm);

  // Show the nearest matching place by default to keep the map uncluttered.
  const visiblePois = mapContext?.showAll
    ? relevantPois
    : relevantPois.slice(0, 1);

  const suggestionPoints = visiblePois
    .map((poi) => locations[poi.node]?.coords)
    .filter(Boolean)
    .map(toLatLng);

  const waypoints = new Set(navigation.waypoints || []);
  const liveAvailability = Object.fromEntries(
    (snapshot?.stations || []).map((station) => [
      station.id,
      station.available,
    ]),
  );

  const closedRoads = new Set(
    (snapshot?.closed_roads || []).map(([a, b]) =>
      [a, b].sort().join("|"),
    ),
  );

  return (
    <MapContainer
      className="map"
      center={center}
      zoom={11}
      scrollWheelZoom
    >
      <MapViewport
        center={center}
        route={route}
        routeSignature={routeSignature}
        suggestionPoints={suggestionPoints}
        waypointPoints={waypointPoints}
        waypointSignature={waypointSignature}
      />

      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />

      {/* Existing road network */}
      {(world.roads || []).map((road) => {
        const from = locations[road.a]?.coords;
        const to = locations[road.b]?.coords;

        if (!from || !to) return null;

        const isClosed = closedRoads.has(
          [road.a, road.b].sort().join("|"),
        );

        return (
          <Polyline
            key={`${road.a}-${road.b}`}
            positions={[toLatLng(from), toLatLng(to)]}
            pathOptions={
              isClosed
                ? { color: "#b91c1c", weight: 4 }
                : {
                    color: road.toll ? "#b45309" : "#94a3b8",
                    weight: 2,
                    dashArray: road.toll ? "6 4" : null,
                  }
            }
          />
        );
      })}

      {/* Planned route returned by the backend */}
      {route.length > 0 && (
        <Polyline
          positions={route}
          pathOptions={{ color: "#2563eb", weight: 6, opacity: 0.9 }}
        />
      )}

      {/* Confirmed navigation waypoints are shown even when already on the
          shortest-path geometry. This makes the accepted stop unmistakable. */}
      {confirmedWaypoints.map(({ node }) => {
        const coordinates = locations[node]?.coords;
        if (!coordinates) return null;
        return (
          <CircleMarker
            key={`confirmed-waypoint-${node}`}
            center={toLatLng(coordinates)}
            radius={11}
            pathOptions={{
              color: "#7c2d12",
              fillColor: "#f97316",
              fillOpacity: 1,
              weight: 4,
            }}
          >
            <Tooltip permanent direction="top">
              Rest stop: {locations[node]?.name || node}
            </Tooltip>
          </CircleMarker>
        );
      })}

      {/* Other intermediate route nodes */}
      {routePath.slice(1, -1).filter((node) => !waypoints.has(node)).map((node, index) => {
        const coordinates = locations[node]?.coords;
        if (!coordinates) return null;
        return (
          <CircleMarker
            key={`via-${node}-${index}`}
            center={toLatLng(coordinates)}
            radius={8}
            pathOptions={{
              color: "#92400e",
              fillColor: "#f59e0b",
              fillOpacity: 1,
              weight: 3,
            }}
          >
            <Tooltip permanent direction="top">
              Via: {locations[node]?.name || node}
            </Tooltip>
          </CircleMarker>
        );
      })}

      {/* Charging stations */}
      {(world.stations || []).map((station) => {
        const coordinates = locations[station.node]?.coords;
        if (!coordinates) return null;

        const available =
          liveAvailability[station.id] ?? station.available;

        return (
          <CircleMarker
            key={station.id}
            center={toLatLng(coordinates)}
            radius={
              waypoints.has(station.id) ||
              mapContext?.categories?.includes("charging")
                ? 10
                : 6
            }
            pathOptions={{
              color: available ? "#15803d" : "#b91c1c",
              fillColor: available ? "#22c55e" : "#ef4444",
              fillOpacity: 0.9,
              weight: mapContext?.categories?.includes("charging") ? 3 : 1,
            }}
          >
            <Popup>
              <strong>{station.name}</strong>
              <br />
              {station.power_kw} kW · {(station.connectors || []).join(", ")}
              {" · "}
              {available ? "available" : "unavailable"}
            </Popup>
          </CircleMarker>
        );
      })}

      {/* Context-aware points of interest. These are previews, not active navigation. */}
      {visiblePois.map((poi) => {
          const coordinates = locations[poi.node]?.coords;
          if (!coordinates) return null;
          const isSuggested = poi.id === mapContext?.suggestedPoiId;

          return (
            <CircleMarker
              key={`context-${poi.id}`}
              center={toLatLng(coordinates)}
              radius={isSuggested ? 13 : 9}
              pathOptions={{
                color: isSuggested ? "#7c2d12" : "#c2410c",
                fillColor: isSuggested ? "#fb923c" : "#fdba74",
                fillOpacity: 0.95,
                weight: isSuggested ? 4 : 2,
              }}
            >
              <Tooltip permanent={isSuggested} direction="top">
                {isSuggested
                  ? `Nearest: ${poi.name} (${poi.distanceKm.toFixed(1)} km)`
                  : poi.name}
              </Tooltip>
              <Popup>
                <strong>{poi.name}</strong>
                <br />
                Category: {poi.category.replace("_", " ")}
                <br />
                Distance: {poi.distanceKm.toFixed(1)} km
                <br />
                Nearest matching place for your request.
              </Popup>
            </CircleMarker>
          );
        })}

      {/* Explicit start marker */}
      {startCoordinates && (
        <CircleMarker
          center={toLatLng(startCoordinates)}
          radius={10}
          pathOptions={{
            color: "#14532d",
            fillColor: "#22c55e",
            fillOpacity: 1,
            weight: 3,
          }}
        >
          <Tooltip permanent direction="top">
            Start: {locations[startLocation]?.name || startLocation}
          </Tooltip>
        </CircleMarker>
      )}

      {/* Current vehicle position */}
      {currentLocation && (
        <CircleMarker
          center={toLatLng(currentLocation)}
          radius={7}
          pathOptions={{
            color: "#111827",
            fillColor: "#facc15",
            fillOpacity: 1,
            weight: 2,
          }}
        >
          <Tooltip direction="bottom">Current car position</Tooltip>
        </CircleMarker>
      )}

      {/* Destination marker */}
      {destinationCoordinates && (
        <CircleMarker
          center={toLatLng(destinationCoordinates)}
          radius={10}
          pathOptions={{
            color: "#1e3a8a",
            fillColor: "#3b82f6",
            fillOpacity: 1,
            weight: 3,
          }}
        >
          <Tooltip permanent direction="top">
            Destination:{" "}
            {locations[destinationLocation]?.name || destinationLocation}
          </Tooltip>
        </CircleMarker>
      )}
    </MapContainer>
  );
}

function TripLocations({
  world,
  selectedStart,
  setSelectedStart,
  selectedDestination,
  setSelectedDestination,
  currentLocation,
  destination,
  onSetStart,
  onSetDestination,
  busy,
}) {
  const locationEntries = useMemo(
    () => Object.entries(world?.locations || {}),
    [world],
  );

  return (
    <div className="card location-controls">
      <div className="location-controls-heading">
        <div>
          <h3>Trip locations</h3>
          <p className="muted">
            Choose locations from the simulator's road network.
          </p>
        </div>
      </div>

      <div className="location-control-row">
        <label>
          Starting location
          <select
            value={selectedStart}
            onChange={(event) => setSelectedStart(event.target.value)}
            disabled={busy || locationEntries.length === 0}
          >
            <option value="">Select starting location</option>
            {locationEntries.map(([id, location]) => (
              <option key={id} value={id}>
                {location.name}
              </option>
            ))}
          </select>
        </label>

        <button
          type="button"
          onClick={onSetStart}
          disabled={busy || !selectedStart || selectedStart === currentLocation}
        >
          {busy ? "Please wait…" : "Set start"}
        </button>
      </div>

      <div className="location-control-row">
        <label>
          Destination
          <select
            value={selectedDestination}
            onChange={(event) =>
              setSelectedDestination(event.target.value)
            }
            disabled={busy || locationEntries.length === 0}
          >
            <option value="">Select destination</option>
            {locationEntries.map(([id, location]) => (
              <option key={id} value={id}>
                {location.name}
              </option>
            ))}
          </select>
        </label>

        <button
          type="button"
          onClick={onSetDestination}
          disabled={
            busy ||
            !selectedDestination ||
            selectedDestination === currentLocation ||
            selectedDestination === destination
          }
        >
          {busy ? "Please wait…" : "Set destination"}
        </button>
      </div>

      <div className="trip-location-summary">
        <span>
          <strong>Start:</strong>{" "}
          {world?.locations?.[currentLocation]?.name ||
            world?.locations?.[selectedStart]?.name ||
            "Not selected"}
        </span>
        <span>
          <strong>Destination:</strong>{" "}
          {world?.locations?.[destination]?.name ||
            world?.locations?.[selectedDestination]?.name ||
            "Not selected"}
        </span>
      </div>
    </div>
  );
}

function Vehicle({ snapshot, stats }) {
  if (!snapshot) return null;

  const vehicle = snapshot.vehicle;
  const driving = snapshot.driving;
  const navigation = snapshot.navigation;

  return (
    
    <div className="card">
      <h3>Vehicle</h3>
      <dl className="kv">
        <dt>Battery</dt>
        <dd>
          {vehicle.battery_pct.toFixed(0)}% ({vehicle.range_km} km range)
        </dd>

        <dt>Speed</dt>
        <dd>
          {vehicle.speed_kmh} km/h · {driving.road_type}
        </dd>

        <dt>Weather</dt>
        <dd>
          {driving.weather}, {driving.outside_temperature_c}°C outside
        </dd>

        <dt>Cabin</dt>
        <dd>
          {vehicle.cabin_temperature_c}°C · AC{" "}
          {vehicle.ac.on
            ? `on ${vehicle.ac.temperature_c}°C`
            : "off"}
        </dd>

        <dt>Time</dt>
        <dd>{driving.time}</dd>

        <dt>Navigation</dt>
        <dd>
          {navigation.active
            ? `${navigation.destination}${
                navigation.waypoints?.length
                  ? ` via ${navigation.waypoints.join(", ")}`
                  : ""
              } · ${navigation.route?.distance_km ?? "—"} km`
            : "inactive"}
        </dd>

        <dt>Messages</dt>
        <dd>{snapshot.messages_sent.length}</dd>

        <dt>Calls</dt>
        <dd>{snapshot.calls.length}</dd>

        <dt>Reminders</dt>
        <dd>{snapshot.reminders.length}</dd>
      </dl>

      {stats && (
        <p className="muted">
          questions {stats.questions} · context lookups{" "}
          {stats.context_lookups} · blocked {stats.blocked} · deferred{" "}
          {stats.deferred}
        </p>
      )}
    </div>
  );
}

function Beliefs({ beliefs, difficulty, world }) {
  if (!beliefs) return null;

  const stationNames = Object.fromEntries(
    (world?.stations || []).map((station) => [
      station.id,
      station.name,
    ]),
  );

  const availability = Object.entries(
    beliefs.station_availability || {},
  )
    .sort((a, b) => a[1] - b[1])
    .slice(0, 4);

  const consumption = beliefs.consumption_factor;
  const routeTime = beliefs.route_time_min;

  return (
    <div className="card">
      <h3>World beliefs</h3>
      <dl className="kv">
        <dt>Driving load</dt>
        <dd>{difficulty}</dd>

        {consumption && (
          <>
            <dt>Energy use</dt>
            <dd>
              {consumption.mean.toFixed(2)} × model (±{" "}
              {consumption.sd.toFixed(2)}, {consumption.observations} obs)
            </dd>
          </>
        )}

        {routeTime && (
          <>
            <dt>Route time</dt>
            <dd>
              {routeTime.mean.toFixed(0)} min (90%:{" "}
              {routeTime.p90.toFixed(0)} min)
            </dd>
          </>
        )}

        {beliefs.p_reach_destination !== undefined && (
          <>
            <dt>P(arrive with reserve)</dt>
            <dd>
              {(beliefs.p_reach_destination * 100).toFixed(0)}%
            </dd>
          </>
        )}
      </dl>

      <h4>Least likely free chargers</h4>
      {availability.map(([id, probability]) => (
        <div className="bar" key={id}>
          <span>{stationNames[id] || id}</span>
          <div>
            <i
              style={{
                width: `${Math.round(probability * 100)}%`,
              }}
            />
          </div>
          <b>{(probability * 100).toFixed(0)}%</b>
        </div>
      ))}
    </div>
  );
}

function Reasoning({ turn }) {
  if (!turn) {
    return (
      <div className="card muted">
        Send a request to see the copilot's reasoning.
      </div>
    );
  }

  return (
    <div className="card reasoning-panel">
  <h3>Reasoning for “{turn.user}”</h3>

      {turn.decision?.kind && (
        <p>
          <span className={`pill ${turn.decision.kind}`}>
            {turn.decision.kind}
          </span>{" "}
          {turn.decision.reason}
          {turn.decision.by && (
            <span className="muted"> ({turn.decision.by})</span>
          )}
        </p>
      )}

      {turn.candidates?.length > 0 && (
        <>
          <h4>Candidate interpretations</h4>
          {turn.candidates.map((candidate) => (
            <div className="bar" key={candidate.id}>
              <span>{candidate.label}</span>
              <div>
                <i
                  style={{
                    width: `${Math.round(candidate.prob * 100)}%`,
                  }}
                />
              </div>
              <b>{(candidate.prob * 100).toFixed(0)}%</b>
            </div>
          ))}
        </>
      )}

      {turn.plan?.length > 0 && (
        <>
          <h4>Plan</h4>
          <ol className="plan">
            {turn.plan.map((step) => (
              <li key={step.id}>
                <code>{step.action}</code>{" "}
                {Object.keys(step.params || {}).length > 0 && (
                  <span className="muted">
                    {JSON.stringify(step.params)}
                  </span>
                )}
                {step.safety_class !== "low" && (
                  <span className="pill confirm">
                    {step.safety_class}
                  </span>
                )}
              </li>
            ))}
          </ol>
        </>
      )}

      {turn.tool_calls?.length > 0 && (
        <>
          <h4>Tool calls</h4>
          <ul className="calls">
            {turn.tool_calls.map((toolCall, index) => (
              <li
                key={index}
                className={toolCall.ok ? "ok" : "bad"}
              >
                {toolCall.ok ? "✓" : "✗"}{" "}
                <code>{toolCall.tool}</code>{" "}
                {toolCall.error && <span>— {toolCall.error}</span>}
              </li>
            ))}
          </ul>
        </>
      )}

      {turn.verdict && (
        <p className="muted">
          Safety gate: {turn.verdict.verdict}
          {turn.verdict.reason && ` — ${turn.verdict.reason}`}
        </p>
      )}
    </div>
  );
}

// Infer a map-preview category from the driver's words. This only highlights
// existing simulator POIs; it never changes the active destination.

function distanceKm(a, b) {
  if (!a || !b) return Number.POSITIVE_INFINITY;
  const toRad = (degrees) => (degrees * Math.PI) / 180;
  const [lon1, lat1] = a;
  const [lon2, lat2] = b;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const h =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) *
      Math.cos(toRad(lat2)) *
      Math.sin(dLon / 2) ** 2;
  return 6371 * 2 * Math.asin(Math.sqrt(h));
}

function findLocationByName(text, locations) {
  const query = text.trim().toLowerCase();
  if (!query) return null;

  const entries = Object.entries(locations || {});
  const exact = entries.find(
    ([id, location]) =>
      id.toLowerCase() === query ||
      location.name.toLowerCase() === query,
  );
  if (exact) return exact;

  const matches = entries
    .filter(
      ([id, location]) =>
        location.name.toLowerCase().includes(query) ||
        query.includes(location.name.toLowerCase()) ||
        id.replaceAll("_", " ").toLowerCase() === query,
    )
    .sort((a, b) => b[1].name.length - a[1].name.length);

  return matches[0] || null;
}

function parseSourceDestinationCommand(message, locations) {
  const patterns = [
    /(?:take me|navigate|go|route me)\s+from\s+(.+?)\s+to\s+(.+?)(?:[.!?]|$)/i,
    /(?:source|start)\s*(?:location)?\s*(?:is|=|:)\s*(.+?)\s+(?:destination|dest)\s*(?:is|=|:)\s*(.+?)(?:[.!?]|$)/i,
  ];

  for (const pattern of patterns) {
    const match = message.match(pattern);
    if (!match) continue;
    const source = findLocationByName(match[1], locations);
    const destination = findLocationByName(match[2], locations);
    if (source && destination) return { source, destination };
  }

  return null;
}

function getMapContextFromUtterance(text) {
  const value = text.toLowerCase();

  if (/\b(tired|sleepy|drowsy|fatigue|rest|break)\b/.test(value)) {
    return {
      mode: "suggestions",
      categories: ["rest_area"],
      reason: "You may need a safe place to rest.",
    };
  }

  if (/\b(tea|coffee|cafe|café|chai)\b/.test(value)) {
    return {
      mode: "suggestions",
      categories: ["cafe"],
      reason: "Showing nearby tea and coffee places.",
    };
  }

  if (/\b(hungry|food|eat|restaurant|lunch|dinner)\b/.test(value)) {
    // The simulator currently models cafes and rest areas, not a separate
    // restaurant category. Show those supported food-related POIs.
    return {
      mode: "suggestions",
      categories: ["cafe", "rest_area"],
      reason: "Showing available food and refreshment stops.",
    };
  }

  if (/\b(charge|charger|charging|battery)\b/.test(value)) {
    return {
      mode: "suggestions",
      categories: ["charging"],
      reason: "Showing charging stations.",
    };
  }

  if (/\b(hospital|medical|emergency|doctor|injured)\b/.test(value)) {
    return {
      mode: "suggestions",
      categories: ["hospital", "pharmacy"],
      reason: "Showing medical locations in the simulator.",
    };
  }

  return null;
}

export default function Copilot() {
  const [world, setWorld] = useState(null);
  const [state, setState] = useState(null);
  const [turns, setTurns] = useState([]);
  const [message, setMessage] = useState("");

  const [preset, setPreset] = useState("default");
  const [config, setConfig] = useState("full_fixed");
  const [presets, setPresets] = useState(["default"]);
  const [configs, setConfigs] = useState(["full_fixed"]);

  const [selectedStart, setSelectedStart] = useState("");
  const [selectedDestination, setSelectedDestination] = useState("");
  const [mapContext, setMapContext] = useState({ mode: "navigation", categories: [], reason: "" });

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const bottom = useRef(null);

  const snapshot = state?.snapshot;
  const navigation = snapshot?.navigation;
  const currentLocation = snapshot?.vehicle?.location;
  const activeDestination = navigation?.destination;

  useEffect(() => {
    let cancelled = false;

    Promise.all([
      call("/world"),
      call("/state"),
      call("/presets"),
      call("/configs"),
    ])
      .then(([worldData, stateData, presetData, configData]) => {
        if (cancelled) return;

        setWorld(worldData);
        setState(stateData);
        setPresets(presetData);
        setConfigs(Object.keys(configData));

        const initialLocation = stateData?.snapshot?.vehicle?.location;
        const initialDestination =
          stateData?.snapshot?.navigation?.destination;

        setSelectedStart(initialLocation || "");
        setSelectedDestination(initialDestination || "");
      })
      .catch((requestError) => {
        if (!cancelled) {
          setError(
            `Cannot reach the copilot API at ${API} (${requestError.message}). Start it with: uvicorn module_10_integration.api:app --port 8001`,
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
    });
  }, [turns]);

  // Keep selectors synchronized with the authoritative backend state.
  useEffect(() => {
    if (currentLocation) setSelectedStart(currentLocation);
    if (activeDestination) setSelectedDestination(activeDestination);
  }, [currentLocation, activeDestination]);

  const send = async (text) => {
    const userMessage = (text ?? message).trim();
    if (!userMessage || busy) return;

    // Preview the nearest relevant POI immediately; this does not change
    // the active route until the copilot executes a navigation action.
    const preview = getMapContextFromUtterance(userMessage);
    if (preview) setMapContext(preview);

    setBusy(true);
    setError("");

    try {
      // Supports commands such as: "Navigate from Home to Cuttack".
      const sourceDestination = parseSourceDestinationCommand(
        userMessage,
        world?.locations,
      );

      let response;
      if (sourceDestination) {
        const [sourceId] = sourceDestination.source;
        const [destinationId, destination] = sourceDestination.destination;

        const startResponse = await call("/start-location", {
          location: sourceId,
        });
        setState(startResponse.state);
        setSelectedStart(sourceId);

        response = await call("/chat", {
          message: `Take me to ${destination.name}`,
        });
        setSelectedDestination(destinationId);
      } else {
        response = await call("/chat", {
          message: userMessage,
        });
      }

      setTurns((previous) => [...previous, response.turn]);
      setState(response.state);
      setMessage("");

      // Keep POI suggestions during clarification and confirmation. Once
      // navigation is actually executed, the map shows the full new route.
      if (
        response.state?.snapshot?.navigation?.active &&
        response.turn?.kind === "done"
      ) {
        setMapContext({
          mode: "navigation",
          categories: [],
          reason: "",
        });
        const destination = response.state.snapshot.navigation.destination;
        if (destination) setSelectedDestination(destination);
      }
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  const act = async (path, body) => {
    if (busy) return;

    setBusy(true);
    setError("");

    try {
      const response = await call(path, body);
      if (response.turn) {
        setTurns((previous) => [...previous, response.turn]);
      }
      setState(response.state);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  /*
   * This calls the additional FastAPI endpoint shown below the file.
   * That endpoint updates the simulator's vehicle location.
   */
  const setStartLocation = async () => {
    if (!selectedStart || busy) return;

    setBusy(true);
    setError("");

    try {
      const response = await call("/start-location", {
        location: selectedStart,
      });

      setState(response.state);
      setSelectedStart(response.location);

      setTurns((previous) => [
        ...previous,
        {
          user: `Set starting location to ${
            world?.locations?.[selectedStart]?.name || selectedStart
          }`,
          reply:
            response.message ||
            "Starting location updated successfully.",
          kind: "done",
        },
      ]);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  const setDestinationLocation = () => {
    if (!selectedDestination || busy) return;

    const destinationName =
      world?.locations?.[selectedDestination]?.name ||
      selectedDestination;

    // Let the existing copilot agent plan, validate and execute navigation.
    // If it requires clarification or confirmation, the existing chat flow handles it.
    send(`Take me to ${destinationName}`);
  };

  const closeRoad = () => {
    const path = navigation?.route?.path || [];

    if (path.length >= 2) {
      act("/event", {
        kind: "road_closed",
        a: path[0],
        b: path[1],
      });
    }
  };

  const stopOffline = () => {
    const stations =
      snapshot?.stations || world?.stations || [];

    const station =
      navigation?.waypoints?.find((waypoint) =>
        stations.some((item) => item.id === waypoint),
      ) ||
      stations.find(
        (item) => item.node === navigation?.destination,
      )?.id;

    if (station) {
      act("/event", {
        kind: "station_offline",
        station,
      });
    }
  };

  const reset = async () => {
    if (busy) return;

    setBusy(true);
    setError("");

    try {
      const nextState = await call("/reset", {
        preset,
        config,
      });

      setState(nextState);
      setTurns([]);

      const resetLocation =
        nextState?.snapshot?.vehicle?.location || "";

      setSelectedStart(resetLocation);
      setSelectedDestination(
        nextState?.snapshot?.navigation?.destination || "",
      );
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  const lastTurn = turns[turns.length - 1];
  const pending = state?.pending;
  return (
    <main className="copilot">
      <section className="left">
        <div className="card controls">
          <label>
            Scenario state
            <select
              value={preset}
              onChange={(event) => setPreset(event.target.value)}
            >
              {presets.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
          </label>

          <label>
            Configuration
            <select
              value={config}
              onChange={(event) => setConfig(event.target.value)}
            >
              {configs.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
          </label>

          <button type="button" onClick={reset} disabled={busy}>
            Reset
          </button>
        </div>

        <TripLocations
          world={world}
          selectedStart={selectedStart}
          setSelectedStart={setSelectedStart}
          selectedDestination={selectedDestination}
          setSelectedDestination={setSelectedDestination}
          currentLocation={currentLocation}
          destination={activeDestination}
          onSetStart={setStartLocation}
          onSetDestination={setDestinationLocation}
          busy={busy}
        />

        <div className="card chat">
          {turns.length === 0 && (
            <p className="muted">
              Try one of the examples below.
            </p>
          )}

          {turns.map((turn, index) => (
            <div key={index}>
              <div className="msg user">{turn.user}</div>
              <div className={`msg bot ${turn.kind}`}>
                <small>
                  {KIND_LABEL[turn.kind] || turn.kind}
                </small>
                {turn.reply}
              </div>
            </div>
          ))}

          <div ref={bottom} />
        </div>

        {pending && (
          <div className="quick">
            {pending === "confirm" ? (
              <>
                <button
                  type="button"
                  onClick={() => send("yes")}
                  disabled={busy}
                >
                  Yes
                </button>
                <button
                  type="button"
                  onClick={() => send("no")}
                  disabled={busy}
                >
                  No
                </button>
              </>
            ) : (
              <span className="muted">
                The copilot is waiting for your answer.
              </span>
            )}
          </div>
        )}

        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault();
            send();
          }}
        >
          <input
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            placeholder="Say something to the copilot…"
            disabled={busy}
          />
          <button disabled={busy || !message.trim()}>
            {busy ? "…" : "Send"}
          </button>
        </form>

        <div className="examples">
          {EXAMPLES.map((example) => (
            <button
              type="button"
              key={example}
              onClick={() => send(example)}
              disabled={busy}
            >
              {example}
            </button>
          ))}
        </div>

        <div className="card trip">
          <h3>While driving</h3>
          <div className="examples">
            <button
              type="button"
              onClick={() => act("/drive", { minutes: 5 })}
              disabled={busy || !navigation?.active}
            >
              Drive 5 min
            </button>

            <button
              type="button"
              onClick={() => act("/drive", { minutes: 20 })}
              disabled={busy || !navigation?.active}
            >
              Drive 20 min
            </button>

            <button
              type="button"
              onClick={closeRoad}
              disabled={busy || !navigation?.active}
            >
              Close a road on the route
            </button>

            <button
              type="button"
              onClick={stopOffline}
              disabled={busy || !navigation?.active}
            >
              Charging stop goes offline
            </button>

            <button
              type="button"
              onClick={() =>
                act("/event", {
                  kind: "drain",
                  factor: 1.8,
                })
              }
              disabled={busy}
            >
              Battery drains 1.8× faster
            </button>
          </div>
        </div>

        {error && <p className="error">{error}</p>}
      </section>

      <section className="right">
        {mapContext?.categories?.length > 0 && (
          <div className="card map-context-banner">
            <strong>Map updated from your request</strong>
            <span>{mapContext.reason}</span>
            <small>
              Highlighted locations are suggestions. Your active route changes
              only after the copilot completes the navigation action.
            </small>
            <button
              type="button"
              onClick={() =>
                setMapContext({ mode: "navigation", categories: [], reason: "" })
              }
              disabled={busy}
            >
              Clear suggestions
            </button>
          </div>
        )}
        <WorldMap
          world={world}
          snapshot={snapshot}
          selectedStart={selectedStart}
          selectedDestination={selectedDestination}
          mapContext={mapContext}
        />

        <div className="grid2">
          <Vehicle snapshot={snapshot} stats={state?.stats} />
          <Reasoning turn={lastTurn} />
          <Beliefs
            beliefs={state?.beliefs}
            difficulty={state?.difficulty}
            world={world}
          />
        </div>
      </section>
    </main>
  );
}
