"""Cold gas roll control simulator, 1-DOF, for sizing the thrusters.

Flies a prescribed straight-up trajectory from launch to apogee and simulates the roll of
the rocket under fin misalignment and a pair of cold gas thrusters fed from the nitrogen
tank shared with the engine. The nozzles are converging-diverging (choked throat, then
supersonic expansion), with a fallback to throat conditions if the flow would separate. The goal is zero roll rate at apogee for payload deployment: the controller
only runs in the last active_window seconds before apogee, and the flight before that is
left alone. Sweeps throat diameter and area ratio and keeps the design with the smallest
integral of |roll rate| over that window.

All inputs are in cold_gas_parameters.yaml. Run this file to print the sweep, or run
plot_cold_gas.py for plots.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

PARAMS_FILE = Path(__file__).with_name("cold_gas_parameters.yaml")

with open(PARAMS_FILE) as f:
    p = yaml.safe_load(f)


# ---- Parameters from the YAML (some are not used by the model yet) ----

# Gas
gas_species = p["gas"]["species"]
gamma = p["gas"]["gamma"]                                  # -
R = p["gas"]["R"]                                          # J/(kg K)

# Tank
tank_shared_with_engine = p["tank"]["shared_with_engine"]
tank_volume = p["tank"]["volume"]                          # m^3
tank_p_i = p["tank"]["initial_pressure"]                   # Pa, at launch
tank_T_i = p["tank"]["initial_temperature"]                # K, at launch
engine_draw = p["tank"]["engine_draw"]

# Feed
feed_mode = p["feed"]["mode"]
regulator_pressure = p["feed"]["regulator_pressure"]       # Pa

# Nozzle
nozzle_type = p["nozzle"]["type"]
throat_diameter = p["nozzle"]["throat_diameter"]           # m, or "sweep"
area_ratio = p["nozzle"]["area_ratio"]                     # exit area / throat area, or "sweep"
separation_pressure_ratio = p["nozzle"]["separation_pressure_ratio"]  # p_e / p_a below which flow separates
discharge_coefficient = p["nozzle"]["discharge_coefficient"]  # -

# Thrusters
thruster_radius = p["thrusters"]["radius"]                 # m
thruster_axial_station = p["thrusters"]["axial_station"]   # m from nose tip
allow_single_firing = p["thrusters"]["allow_single_firing"]
nozzles = p["thrusters"]["nozzles"]                        # list of dicts: id, side, roll_sign

# Valve
valve_open_delay = p["valve"]["open_delay"]                # s
valve_close_delay = p["valve"]["close_delay"]              # s
valve_min_on_time = p["valve"]["min_on_time"]              # s

# Actuation
actuation_mode = p["actuation"]["mode"]
pulse_modulation = p["actuation"]["pulse_modulation"]
pulse_period = p["actuation"]["pulse_period"]              # s

# Controller
controller_type = p["controller"]["type"]
controller_sample_rate = p["controller"]["sample_rate"]    # Hz
controller_deadband = p["controller"]["deadband"]          # rad/s
gyro_noise = p["controller"]["gyro_noise"]                 # rad/s
deadband_kick_fraction = p["controller"]["deadband_kick_fraction"]  # -
integral_gain = p["controller"]["integral_gain"]           # N m per rad
controller_active_from = p["controller"]["active_from"]    # "launch", "burnout" or "before_apogee"
controller_active_window = p["controller"]["active_window"]  # s before apogee, for "before_apogee"

# Rocket
roll_inertia_launch = p["rocket"]["roll_inertia_launch"]   # kg m^2
roll_inertia_burnout = p["rocket"]["roll_inertia_burnout"] # kg m^2

# Fins
fin_count = p["fins"]["count"]
fin_area = p["fins"]["area"]                               # m^2, one fin
fin_CN_alpha = p["fins"]["CN_alpha"]                       # 1/rad, one fin
fin_y_cp = p["fins"]["y_cp"]                               # m
fin_misalignment_tolerance_deg = p["fins"]["misalignment_tolerance_deg"]  # deg
fin_misalignment_case = p["fins"]["misalignment_case"]

# Flight
trajectory = p["flight"]["trajectory"]
max_q = p["flight"]["max_q"]                               # Pa

# Simulation
sim_dof = p["simulation"]["dof"]
dt = p["simulation"]["dt"]                                 # s
t_end = p["simulation"]["t_end"]                           # s
monte_carlo_runs = p["simulation"]["monte_carlo_runs"]
throat_sweep = p["simulation"]["throat_sweep"]             # m: min, max, step
area_ratio_sweep = p["simulation"]["area_ratio_sweep"]     # exit area / throat area


# ---- Constants ----
C_p = R*gamma/(gamma-1)                         # J/(kg K), specific heat at constant pressure
C_v = R/(gamma-1)                               # J/(kg K), specific heat at constant volume
T_ratio = 2 / (gamma + 1)                       # T*/T0, throat over tank temperature
p_ratio = T_ratio ** (gamma / (gamma - 1))      # p*/p0, throat over tank pressure (0.528)
rho_ratio = T_ratio ** (1 / (gamma - 1))        # rho*/rho0, throat over tank density (0.634)
g0 = 9.81                                       # m/s^2


# Notation in the functions below:
#   p0, T0   tank (stagnation) pressure and temperature at the current step, Pa and K
#   p_i, T_i tank pressure and temperature at launch, Pa and K
#   _s       value at the throat (the "star" values)
#   p_a      outside air pressure, Pa


# ---- Nozzle: choked throat, converging or converging-diverging ----

def throat_area(d_t, C_d):
    """Effective throat area, m^2. d_t: throat diameter, m. C_d: discharge coefficient."""
    return C_d * np.pi * d_t**2 / 4


def is_choked(p0, p_a):
    """True while the outside pressure is low enough for Mach 1 at the throat."""
    return p_a / p0 < p_ratio


def throat_state(p0, T0):
    """Gas state at the throat from the tank state."""
    T_s = T0 * T_ratio                  # K, throat temperature
    p_s = p0 * p_ratio                  # Pa, throat pressure
    rho_s = p0 / (R * T0) * rho_ratio   # kg/m^3, throat density (tank density times ratio)
    v_s = np.sqrt(gamma * R * T_s)      # m/s, throat speed = local speed of sound
    return T_s, p_s, rho_s, v_s


@lru_cache(maxsize=None)                    # same eps every step, so solve it once
def exit_mach(eps):
    """Supersonic exit Mach number for area ratio eps = A_e / A*, from the area-Mach relation
    A/A* = (1/M) * (T_ratio * (1 + (gamma-1)/2 * M^2))^((gamma+1)/(2(gamma-1))), by bisection."""
    def area(M):
        return (T_ratio * (1 + 0.5 * (gamma - 1) * M**2)) ** ((gamma + 1) / (2 * (gamma - 1))) / M
    lo, hi = 1.0, 20.0
    for _ in range(100):
        M = 0.5 * (lo + hi)
        if area(M) < eps:
            lo = M
        else:
            hi = M
    return 0.5 * (lo + hi)


def nozzle_flow(p0, T0, A_eff, p_a, eps=None):
    """Mass flow (kg/s) and thrust (N) of one open nozzle. A_eff: effective throat area, m^2.
    eps: exit/throat area ratio for a converging-diverging nozzle, None for converging only.

    Converging-diverging: the exit Mach number, and so p_e/p0 and T_e/T0, are fixed by eps.
    If p_e falls below separation_pressure_ratio * p_a, the flow is treated as separated and
    the nozzle as converging only (gas leaves at throat conditions).
    """
    if not is_choked(p0, p_a):
        raise ValueError("Nozzle not choked: the choked equations do not apply.")
    T_s, p_s, rho_s, v_s = throat_state(p0, T0)
    m_dot = rho_s * v_s * A_eff                 # kg/s, mass through the throat
    if eps is not None:
        M_e = exit_mach(eps)
        T_e = T0 / (1 + 0.5 * (gamma - 1) * M_e**2)          # K, exit temperature
        p_e = p0 * (T_e / T0) ** (gamma / (gamma - 1))       # Pa, exit pressure
        if p_e >= separation_pressure_ratio * p_a:
            v_e = M_e * np.sqrt(gamma * R * T_e)             # m/s, exit speed
            A_e = eps * A_eff / discharge_coefficient        # m^2, geometric exit area
            return m_dot, m_dot * v_e + (p_e - p_a) * A_e
    F = m_dot * v_s + (p_s - p_a) * A_eff       # N, momentum term + pressure term
    return m_dot, F


# ---- Feed ----

def feed_pressure(p_tank):
    """Pressure the nozzles see, Pa. p_tank: current tank pressure, Pa.

    For an ideal gas a regulator does not change the temperature,
    so the nozzles see the tank temperature in both modes.
    """
    if feed_mode == "regulated":
        return min(regulator_pressure, p_tank)   # held at the setting until the tank drops below it
    if feed_mode == "blowdown":
        return p_tank                            # nozzles see the tank directly
    raise ValueError(f"feed mode is {feed_mode!r}, expected 'regulated' or 'blowdown'")


# ---- Tank: adiabatic blowdown ----

def tank_initial_mass(p_i, T_i, V):
    """Gas mass in the tank at launch, kg. V: tank volume, m^3. Ideal gas."""
    return p_i * V / (R * T_i)


def drain_tank(m, m_dot_total, dt):
    """Tank mass after one step, kg. m_dot_total: engine draw + all open nozzles, kg/s."""
    return m - m_dot_total * dt


def tank_state(m, m_i, p_i, T_i):
    """Tank pressure (Pa) and temperature (K) from the gas left, no heat from the walls.
    m: current mass, kg. m_i: mass at launch, kg."""
    p0 = p_i * (m / m_i) ** gamma           # adiabatic: p proportional to rho^gamma
    T0 = T_i * (p0 / p_i) ** (R / C_p)      # adiabatic: T/T_i = (p/p_i)^((gamma-1)/gamma)
    return p0, T0


# ---- Torque and roll ----

def pair_torque(F, r):
    """Roll torque of one firing pair, N m. F: thrust per nozzle, N. r: lever arm, m."""
    return 2 * F * r


def dynamic_pressure(rho_air, v):
    """q, Pa. rho_air: air density, kg/m^3. v: rocket speed, m/s."""
    return 0.5 * rho_air * v**2


def fin_torque(q, v, omega, deltas):
    """Roll torque from the fins, N m: misalignment minus spin damping.
    q: Pa. v: m/s. omega: roll rate, rad/s. deltas: misalignment of each fin, rad, with sign."""
    if v <= 0:
        return 0.0
    K = q * fin_area * fin_CN_alpha * fin_y_cp     # N m per rad of net fin angle
    return K * (np.sum(deltas) - fin_count * omega * fin_y_cp / v)


def roll_step(omega, phi, tau_total, I, dt):
    """Advance roll by one step (semi-implicit Euler).
    omega: rad/s. phi: roll angle, rad. tau_total: thrusters + fins, N m. I: roll inertia, kg m^2."""
    alpha = tau_total / I                   # rad/s^2
    omega = omega + alpha * dt
    phi = phi + omega * dt                  # uses the new omega
    return omega, phi


# ---- Flight: prescribed straight-up profile ----
# Burn: constant acceleration from rest to the burnout speed.
# Coast: deceleration g only (no drag) until apogee.
# The burnout speed is chosen so that q peaks at max_q, at burnout.

def isa(h):
    """Air density (kg/m^3) and pressure (Pa) at altitude h (m), standard atmosphere below 11 km."""
    T = 288.15 - 0.0065 * h                 # K
    p_air = 101325.0 * (T / 288.15) ** 5.2559
    rho_air = p_air / (287.05 * T)
    return rho_air, p_air


def burnout_speed_for_max_q(q_max, t_burn):
    """Burnout speed (m/s) that gives q = q_max at burnout, by bisection."""
    lo, hi = 1.0, 2000.0
    for _ in range(100):
        v = 0.5 * (lo + hi)
        rho_air, _ = isa(0.5 * v * t_burn)  # burnout altitude under constant acceleration
        if dynamic_pressure(rho_air, v) > q_max:
            hi = v
        else:
            lo = v
    return 0.5 * (lo + hi)


t_burn = engine_draw["burn_time"]                           # s
v_burnout = burnout_speed_for_max_q(max_q, t_burn)          # m/s
h_burnout = 0.5 * v_burnout * t_burn                        # m
t_apogee = t_burn + v_burnout / g0                          # s


def flight_state(t):
    """Altitude (m) and speed (m/s) at time t (s)."""
    if t < t_burn:
        v = v_burnout * t / t_burn
        return 0.5 * v * t, v
    tc = t - t_burn
    return h_burnout + v_burnout * tc - 0.5 * g0 * tc**2, v_burnout - g0 * tc


# ---- Rocket ----

def roll_inertia(t):
    """Roll inertia (kg m^2), straight line from launch to burnout value, then constant."""
    s = min(t / t_burn, 1.0)
    return roll_inertia_launch + (roll_inertia_burnout - roll_inertia_launch) * s


def fin_deltas():
    """Misalignment of each fin, rad. all_same_direction: every fin at +tolerance (worst roll case)."""
    if fin_misalignment_case == "all_same_direction":
        return np.full(fin_count, np.radians(fin_misalignment_tolerance_deg))
    raise ValueError(f"unknown misalignment case {fin_misalignment_case!r}")


# ---- Controller: impulse_cancel_pi, width-modulated pulses ----

def controller_pulse(omega_meas, d_hat, p0, T0, A_eff, p_a, I, K_i, eps):
    """Pulse for this period: (width in s, roll sign of the pair, new fin torque estimate).

    1. Integral term: d_hat, the estimated steady disturbance torque (N m), grows by
       K_i * omega_meas * T each period, clamped to the torque the thrusters can give.
    2. Angular impulse wanted from the thrusters over the next period:
       H = -(I * omega_meas + d_hat * T).
    3. Deadband: no pulse if |H| / I is below the larger of the fixed deadband and
       deadband_kick_fraction times the smallest kick a pulse can give right now.
    4. Width = |H| / (2 F r), plus the valve delay difference, clamped to
       [min_on_time, pulse_period].
    Knows the true tank pressure. Width 0 means no pulse.
    """
    T = 1 / controller_sample_rate
    if p0 <= 0 or not is_choked(p0, p_a):
        return 0.0, 0, d_hat
    _, F = nozzle_flow(p0, T0, A_eff, p_a, eps)
    tau_max = pair_torque(F, thruster_radius)                        # N m, one pair fully open

    d_hat = float(np.clip(d_hat + K_i * omega_meas * T, -tau_max, tau_max))
    H = -(I * omega_meas + d_hat * T)                                # N m s

    shortest = valve_min_on_time - valve_open_delay + valve_close_delay   # s, delivered
    min_kick = tau_max * shortest / I                                # rad/s, smallest change in omega
    if abs(H) / I < max(controller_deadband, deadband_kick_fraction * min_kick):
        return 0.0, 0, d_hat

    width = abs(H) / tau_max + (valve_open_delay - valve_close_delay)
    width = min(max(width, valve_min_on_time), pulse_period)
    return width, int(np.sign(H)), d_hat


# ---- Valve ----

def valve_open(t, start, width):
    """True if a pulse commanded at `start` with `width` is delivering gas at time t."""
    return width > 0 and start + valve_open_delay <= t < start + width + valve_close_delay


# ---- Simulation ----

def run_flight(d_t, eps=None, K_i=None, seed=0):
    """Fly launch to apogee with throat diameter d_t (m), nozzle area ratio eps
    (None = converging only) and integral gain K_i (N m per rad, default from the YAML).
    Returns time histories and a summary."""
    K_i = integral_gain if K_i is None else K_i
    rng = np.random.default_rng(seed)
    A_eff = throat_area(d_t, discharge_coefficient)
    deltas = fin_deltas()
    n = int(t_apogee / dt)
    steps_per_sample = int(round(1 / (controller_sample_rate * dt)))

    t_start = {"launch": 0.0, "burnout": t_burn,                       # s, controller switches on
               "before_apogee": t_apogee - (controller_active_window or 0.0)}[controller_active_from]
    m_i = tank_initial_mass(tank_p_i, tank_T_i, tank_volume)
    m = m_i
    omega, phi = 0.0, 0.0
    pulse = (0.0, 0.0, 0)        # current pulse: start, width, sign
    prev = (0.0, 0.0, 0)         # previous pulse, may still be closing
    thruster_gas = 0.0
    tank_empty = False
    d_hat = 0.0                  # controller memory: fin torque estimate, N m

    out = {k: np.zeros(n) for k in
           ("t", "h", "v", "q", "omega", "phi", "tau_thr", "tau_fin", "p0", "T0", "m", "width")}

    # Each step: flight state, tank state, controller (every sample), valves and thrust,
    # fin torque, roll update, tank drain, record.
    for k in range(n):
        t = k * dt
        h, v = flight_state(t)
        rho_air, p_a = isa(h)
        q = dynamic_pressure(rho_air, v)
        I = roll_inertia(t)
        p0, T0 = tank_state(m, m_i, tank_p_i, tank_T_i) if m > 0 else (0.0, tank_T_i)
        p_feed = feed_pressure(p0)

        if k % steps_per_sample == 0 and t >= t_start:
            omega_meas = omega + rng.normal(0.0, gyro_noise)
            width, sign, d_hat = controller_pulse(omega_meas, d_hat, p_feed, T0, A_eff, p_a, I, K_i, eps)
            prev, pulse = pulse, (t, width, sign)
            out["width"][k] = width

        tau_thr, m_dot_thr = 0.0, 0.0
        for start, width, sign in (prev, pulse):
            if valve_open(t, start, width) and p_feed > 0 and is_choked(p_feed, p_a):
                m_dot, F = nozzle_flow(p_feed, T0, A_eff, p_a, eps)
                tau_thr += sign * pair_torque(F, thruster_radius)
                m_dot_thr += 2 * m_dot          # both nozzles of the pair

        tau_fin = fin_torque(q, v, omega, deltas)
        omega, phi = roll_step(omega, phi, tau_thr + tau_fin, I, dt)

        m_dot_engine = engine_draw["mass_flow"] if t < t_burn else 0.0
        m = drain_tank(m, m_dot_engine + m_dot_thr, dt)
        thruster_gas += m_dot_thr * dt
        if m <= 0:
            m, tank_empty = 0.0, True

        for key, val in (("t", t), ("h", h), ("v", v), ("q", q), ("omega", omega), ("phi", phi),
                         ("tau_thr", tau_thr), ("tau_fin", tau_fin), ("p0", p0), ("T0", T0), ("m", m)):
            out[key][k] = val

    out["summary"] = {
        "d_t": d_t,
        "eps": eps,
        "K_i": K_i,
        "J": np.sum(np.abs(out["omega"][out["t"] >= t_start])) * dt,   # rad, integral of |omega|
                                                     # while the controller is on
        "omega_burnout": out["omega"][int(t_burn / dt)],   # rad/s, spin when the controller starts
        "omega_apogee": out["omega"][-1],            # rad/s
        "thruster_gas": thruster_gas,                # kg
        "tank_empty": tank_empty,
        "max_abs_omega": np.max(np.abs(out["omega"])),
        "p_burnout": out["p0"][int(t_burn / dt)],    # Pa, tank pressure at engine burnout
        "p_final": out["p0"][-1],                    # Pa, tank pressure at apogee
    }
    return out


def sweep():
    """Run the flight for every throat diameter (and area ratio, for a converging-diverging
    nozzle) in the sweeps. Returns the summaries."""
    d_values = np.arange(throat_sweep["min"], throat_sweep["max"] + 1e-12, throat_sweep["step"])
    eps_values = area_ratio_sweep if nozzle_type == "converging_diverging" else [None]
    return [run_flight(d, eps)["summary"] for eps in eps_values for d in d_values]


def best(summaries):
    """Summary with the smallest integral of |omega|."""
    return min(summaries, key=lambda s: s["J"])


if __name__ == "__main__":
    print(f"burnout {v_burnout:.0f} m/s at {h_burnout:.0f} m, apogee at {t_apogee:.1f} s")
    results = sweep()
    print("  eps   best d (mm)   J (rad)  w apogee (rad/s)  gas (kg)")
    for eps in sorted({r["eps"] for r in results}, key=lambda e: -1 if e is None else e):
        s = best([r for r in results if r["eps"] == eps])
        print(f"{str(eps):>5}  {s['d_t']*1e3:11.2f}  {s['J']:8.3f}  {s['omega_apogee']:15.4f}  "
              f"{s['thruster_gas']:8.4f}")
    b = best(results)
    print(f"best: throat {b['d_t']*1e3:.2f} mm, area ratio {b['eps']} (J = {b['J']:.3f} rad)")
