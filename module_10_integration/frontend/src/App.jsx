import { useEffect, useState } from "react";
import Copilot from "./Copilot";
import "./copilot.css";

const API =
  import.meta.env.VITE_COPILOT_API ||
  "http://localhost:8001";

const STORAGE_KEY = "in_car_copilot_vehicle_profile";

export default function App() {
  const [ready, setReady] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [form, setForm] = useState({
    model: "",
    ac_temperature_c: 24,
    fan_speed: 2,
    ac_on: true,
    cabin_temperature_c: 31,
  });

  const update = (key, value) => {
    setForm((prev) => ({
      ...prev,
      [key]: value,
    }));
  };

  async function saveVehicle(profile) {
    const response = await fetch(
      `${API}/vehicle-config`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(profile),
      }
    );

    if (!response.ok) {
      throw new Error("Could not save vehicle information");
    }

    return response.json();
  }

  useEffect(() => {
    const saved = localStorage.getItem(STORAGE_KEY);

    if (!saved) return;

    const profile = JSON.parse(saved);

    setForm(profile);

    saveVehicle(profile)
      .then(() => setReady(true))
      .catch((err) => setError(err.message));
  }, []);

  const submit = async (e) => {
    e.preventDefault();

    setLoading(true);
    setError("");

    try {
      const profile = {
        ...form,
        model: form.model.trim(),
        ac_temperature_c: Number(form.ac_temperature_c),
        fan_speed: Number(form.fan_speed),
        cabin_temperature_c: Number(
          form.cabin_temperature_c
        ),
      };

      await saveVehicle(profile);

      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(profile)
      );

      setReady(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  if (ready) {
    return (
      <div className="shell">
        <nav className="tabs">
          <strong>
            Ambiguity-Aware In-Car Copilot
          </strong>
        </nav>

        <Copilot />
      </div>
    );
  }

  return (
    <main className="vehicle-setup-page">
      <form
        className="vehicle-setup-card"
        onSubmit={submit}
      >
        <div className="setup-mark">
          CAR / COPILOT
        </div>

        <h1>Set up your vehicle</h1>

        <p className="setup-intro">
          Enter your vehicle information before
          starting your copilot.
        </p>

        <label>
          Vehicle make and model

          <input
            required
            placeholder="e.g. Tata Nexon EV"
            value={form.model}
            onChange={(e) =>
              update("model", e.target.value)
            }
          />
        </label>

        <label>
          Current AC temperature (°C)

          <input
            type="number"
            min="16"
            max="30"
            value={form.ac_temperature_c}
            onChange={(e) =>
              update("ac_temperature_c", e.target.value)
            }
          />
        </label>

        <label>
          Fan speed

          <select
            value={form.fan_speed}
            onChange={(e) =>
              update("fan_speed", e.target.value)
            }
          >
            {[1, 2, 3, 4, 5].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>

        <label>
          Cabin temperature (°C)

          <input
            type="number"
            min="10"
            max="60"
            value={form.cabin_temperature_c}
            onChange={(e) =>
              update("cabin_temperature_c", e.target.value)
            }
          />
        </label>

        <label>
          AC status

          <select
            value={String(form.ac_on)}
            onChange={(e) =>
              update("ac_on", e.target.value === "true")
            }
          >
            <option value="true">ON</option>
            <option value="false">OFF</option>
          </select>
        </label>

        {error && (
          <p className="setup-error">{error}</p>
        )}

        <button
          className="setup-submit"
          type="submit"
          disabled={loading}
        >
          {loading
            ? "Saving..."
            : "Save details & open copilot"}
        </button>
      </form>
    </main>
  );
}