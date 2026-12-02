import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
import networkx as nx

quality = ctrl.Antecedent(np.arange(0, 11, 1), "quality")
service = ctrl.Antecedent(np.arange(0, 11, 1), "service")
tip = ctrl.Consequent(np.arange(0, 26, 1), "tip")

quality.automf(3)
service.automf(3)

tip["low"] = fuzz.trimf(tip.universe, [0, 0, 13])
tip["medium"] = fuzz.trimf(tip.universe, [0, 13, 25])
tip["high"] = fuzz.trimf(tip.universe, [13, 25, 25])

quality["average"].view()
plt.savefig("p9_quality.png", dpi=150, bbox_inches="tight")
plt.show()

service.view()
plt.savefig("p9_service.png", dpi=150, bbox_inches="tight")
plt.show()

tip.view()
plt.savefig("p9_tip.png", dpi=150, bbox_inches="tight")
plt.show()

rule1 = ctrl.Rule(quality["poor"] | service["poor"], tip["low"])
rule2 = ctrl.Rule(service["average"], tip["medium"])
rule3 = ctrl.Rule(service["good"] | quality["good"], tip["high"])

fig, ax = plt.subplots()
nx.draw(rule1.graph, ax=ax)
plt.savefig("p9_rule1.png", dpi=150, bbox_inches="tight")
plt.show()

tipping_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
tipping = ctrl.ControlSystemSimulation(tipping_ctrl)

tipping.input["quality"] = 6.5
tipping.input["service"] = 9.8
tipping.compute()

print(tipping.output["tip"])
tip.view(sim=tipping)
plt.savefig("p9_tip_sim.png", dpi=150, bbox_inches="tight")
plt.show()
