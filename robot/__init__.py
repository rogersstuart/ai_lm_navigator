"""Hardware-abstracted robot autonomy stack (sim = AI2-THOR digital twin; target = Pi 5).

Everything above `sensors.SensorSource` is hardware-agnostic, so the same perception ->
map -> plan -> control pipeline runs in AI2-THOR and on the real robot by swapping only the
SensorSource (and, later, the depth back-end: AI2-THOR depth in sim -> Depth-Anything V2 on
the Hailo HAT on the Pi). See CLAUDE.md for the staged plan.
"""
