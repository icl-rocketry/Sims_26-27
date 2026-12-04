from pathlib import Path
import yaml
import numpy as np
PARAMS_FILE = Path(__file__).with_name("cold_gas_parameters.yaml")

with open(PARAMS_FILE) as f:
    p = yaml.safe_load(f)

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
throat_diameter = p["nozzle"]["throat_diameter"]           # m
exit_diameter = p["nozzle"]["exit_diameter"]               # m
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

# Rocket
roll_inertia_launch = p["rocket"]["roll_inertia_launch"]   # kg m^2
roll_inertia_burnout = p["rocket"]["roll_inertia_burnout"] # kg m^2

# Fins
fin_count = p["fins"]["count"]
fin_area = p["fins"]["area"]                               # m^2, one fin
fin_CN_alpha = p["fins"]["CN_alpha"]                       # 1/rad, one fin
fin_y_cp = p["fins"]["y_cp"]                               # m
fin_misalignment_tolerance_deg = p["fins"]["misalignment_tolerance_deg"]  # deg

# Flight
trajectory = p["flight"]["trajectory"]
max_q = p["flight"]["max_q"]                               # Pa

# Simulation
sim_dof = p["simulation"]["dof"]
dt = p["simulation"]["dt"]                                 # s
t_end = p["simulation"]["t_end"]                           # s
monte_carlo_runs = p["simulation"]["monte_carlo_runs"]


# Minimal simulator 1DOF for sizing, Converging Nozzle

"""Constants"""
C_p = R*gamma/(gamma-1)                         # J/(kg K), specific heat at constant pressure
C_v = R/(gamma-1)                               # J/(kg K), specific heat at constant volume
T_ratio = 2 / (gamma + 1)                       # T*/T0, throat over tank temperature
p_ratio = T_ratio ** (gamma / (gamma - 1))      # p*/p0, throat over tank pressure (0.528)
rho_ratio = T_ratio ** (1 / (gamma - 1))        # rho*/rho0, throat over tank density (0.634)


# Notation in the functions below:
#   p0, T0   tank (stagnation) pressure and temperature at the current step, Pa and K
#   p_i, T_i tank pressure and temperature at launch, Pa and K
#   _s       value at the throat (the "star" values)
#   p_a      outside air pressure, Pa


"""Nozzle: converging, choked"""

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


def nozzle_flow(p0, T0, A_eff, p_a):
    """Mass flow (kg/s) and thrust (N) of one open nozzle. A_eff: effective throat area, m^2."""
    if not is_choked(p0, p_a):
        raise ValueError("Nozzle not choked: the choked equations do not apply.")
    T_s, p_s, rho_s, v_s = throat_state(p0, T0)
    m_dot = rho_s * v_s * A_eff                 # kg/s, mass through the throat
    F = m_dot * v_s + (p_s - p_a) * A_eff       # N, momentum term + pressure term
    return m_dot, F


"""Feed"""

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


"""Tank: adiabatic blowdown"""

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


"""Torque and roll"""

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
