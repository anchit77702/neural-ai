"""
visualize_brain.py

Reads every neuron (.json file) from the memory/ folder and builds
an interactive HTML network graph so you can SEE the brain's
structure instead of reading printed text.

Usage:
    python3 visualize_brain.py

Output:
    brain_graph.html  (open this in any browser)

Design notes:
- Node size + color reflect importance (bigger / brighter = more
  important, e.g. hub concepts like "noun" or "fruit").
- External links (taught directly) are drawn as solid edges.
- Internal links (self-discovered during consolidation) are drawn
  as dashed edges, so you can visually tell taught vs. discovered
  connections apart.
- This is read-only. It never modifies memory/, it only reads it.
"""

import os
import json
from datetime import datetime


MEMORY_DIR = "memory"
OUTPUT_FILE = "brain_graph.html"


def load_all_neurons(memory_dir):

    if not os.path.isdir(memory_dir):

        print(f"No '{memory_dir}/' folder found. Train the brain first.")
        return {}

    neurons = {}

    for filename in os.listdir(memory_dir):

        if not filename.endswith(".json"):

            continue

        if filename == "_training_log.json":

            continue

        filepath = os.path.join(memory_dir, filename)

        with open(filepath, "r") as f:

            data = json.load(f)

        neurons[data["name"]] = data

    return neurons


def load_all_experiences(memory_dir):
    """
    Reads every experience (.json file) from memory/experiences/.
    Returns an empty list if that folder doesn't exist yet (a brain
    trained before #32 was added, or one with no events taught).
    """

    experience_dir = os.path.join(memory_dir, "experiences")

    if not os.path.isdir(experience_dir):

        return []

    experiences = []

    for filename in os.listdir(experience_dir):

        if not filename.endswith(".json"):

            continue

        filepath = os.path.join(experience_dir, filename)

        with open(filepath, "r") as f:

            data = json.load(f)

        experiences.append(data)

    return experiences


def importance_to_size(importance, min_size=10, max_size=50):
    """
    Scales a neuron's importance into a node radius for display.
    Uses a soft cap so one giant hub doesn't make every other
    node invisible by comparison.
    """

    capped = min(importance, 100)

    size = min_size + (capped / 100) * (max_size - min_size)

    return round(size, 1)


def importance_to_color(importance):
    """
    Low importance -> cool blue/gray.
    High importance -> warm orange/red.
    Gives an at-a-glance sense of which neurons matter most.
    """

    capped = min(importance, 100) / 100  # 0.0 - 1.0

    # interpolate from a cool blue (low) to a warm red (high)
    r = int(70 + capped * (235 - 70))
    g = int(130 + capped * (90 - 130))
    b = int(220 + capped * (60 - 220))

    return f"rgb({r},{g},{b})"


def build_graph_data(neurons, experiences=None):

    if experiences is None:

        experiences = []

    edges = []
    edge_counter = [0]

    def next_edge_id():

        edge_counter[0] += 1
        return f"e{edge_counter[0]}"

    seen_node_names = set()

    nodes = []

    # ---- nodes ----
    for name, data in neurons.items():

        importance = data.get("importance", 0.0)
        strength = data.get("strength", 1)
        link_count = len(data.get("links", {})) + len(data.get("internal_links", {}))

        nodes.append({
            "id": name,
            "label": name,
            "value": importance_to_size(importance),
            "color": importance_to_color(importance),
            "title": (
                f"<b>{name}</b><br>"
                f"Importance: {round(importance, 2)}<br>"
                f"Strength: {strength}<br>"
                f"Connections: {link_count}"
            ),
        })

        seen_node_names.add(name)

    # ---- edges ----
    # external links = taught directly -> solid line
    # internal links  = self-discovered  -> dashed line
    # experiences     = events (#32)     -> purple, labeled with the
    #                                       action, toggleable layer
    for name, data in neurons.items():

        for target, weight in data.get("links", {}).items():

            if target not in seen_node_names:

                # target was referenced but never became its own
                # saved neuron (shouldn't normally happen, but
                # skip safely rather than crash the visualizer)
                continue

            edges.append({
                "id": next_edge_id(),
                "from": name,
                "to": target,
                "value": weight,
                "dashes": False,
                "color": {"color": "#888888", "opacity": 0.6},
                "baseOpacity": 0.6,
                "title": f"{name} -> {target} (taught, weight {weight})",
                "edgeType": "external",
            })

        for target, weight in data.get("internal_links", {}).items():

            if target not in seen_node_names:

                continue

            edges.append({
                "id": next_edge_id(),
                "from": target,
                "to": name,
                "value": weight,
                "dashes": True,
                "color": {"color": "#e07b39", "opacity": 0.5},
                "baseOpacity": 0.5,
                "title": f"{target} -> {name} (self-discovered, weight {weight})",
                "edgeType": "internal",
            })

    # ---- experience edges (#32) ----
    # subject -> action -> object becomes two edges if object exists
    # (subject->action, action->object), or one edge (subject->action)
    # if intransitive. Drawn distinctly: purple, labeled, slightly
    # thicker so a chain of events is visually traceable.
    for exp in experiences:

        subject = exp.get("subject")
        action = exp.get("action")
        obj = exp.get("obj")
        weight = exp.get("weight", 1)

        if subject not in seen_node_names or action not in seen_node_names:

            continue

        edges.append({
            "id": next_edge_id(),
            "from": subject,
            "to": action,
            "value": weight,
            "dashes": [2, 4],
            "color": {"color": "#a259e6", "opacity": 0.75},
            "baseOpacity": 0.75,
            "title": f"{subject} -{action}-> {obj if obj else '(nothing)'} (experience, weight {weight})",
            "edgeType": "experience",
            "label": action if not obj else "",
            "font": {"color": "#c9a3f0", "size": 10, "strokeWidth": 0},
        })

        if obj and obj in seen_node_names:

            edges.append({
                "id": next_edge_id(),
                "from": action,
                "to": obj,
                "value": weight,
                "dashes": [2, 4],
                "color": {"color": "#a259e6", "opacity": 0.75},
                "baseOpacity": 0.75,
                "title": f"{subject} -{action}-> {obj} (experience, weight {weight})",
                "edgeType": "experience",
            })

    return nodes, edges


def build_html(nodes, edges):

    nodes_json = json.dumps(nodes)
    edges_json = json.dumps(edges)

    total_neurons = len(nodes)
    external_edges = sum(1 for e in edges if e.get("edgeType") == "external")
    internal_edges = sum(1 for e in edges if e.get("edgeType") == "internal")
    experience_edges = sum(1 for e in edges if e.get("edgeType") == "experience")
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Growing Brain — Network Visualizer</title>
<script src="https://unpkg.com/vis-network@9.1.6/dist/vis-network.min.js"></script>
<style>
  body {{
    margin: 0;
    font-family: -apple-system, Segoe UI, Roboto, sans-serif;
    background: #11141a;
    color: #e8e8ec;
  }}
  #header {{
    padding: 16px 24px;
    border-bottom: 1px solid #2a2f3a;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }}
  #header h1 {{
    font-size: 18px;
    margin: 0;
    font-weight: 600;
  }}
  #stats {{
    font-size: 13px;
    color: #9aa3b2;
    display: flex;
    gap: 18px;
  }}
  #stats span b {{
    color: #e8e8ec;
  }}
  #legend {{
    padding: 10px 24px;
    font-size: 12px;
    color: #9aa3b2;
    display: flex;
    gap: 24px;
    align-items: center;
    border-bottom: 1px solid #2a2f3a;
    flex-wrap: wrap;
  }}
  .legend-item {{
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .swatch {{
    width: 14px;
    height: 14px;
    border-radius: 50%;
    display: inline-block;
  }}
  .line-solid {{
    width: 20px;
    height: 0;
    border-top: 2px solid #888888;
    display: inline-block;
  }}
  .line-dashed {{
    width: 20px;
    height: 0;
    border-top: 2px dashed #e07b39;
    display: inline-block;
  }}
  .line-experience {{
    width: 20px;
    height: 0;
    border-top: 2px dashed #a259e6;
    display: inline-block;
  }}
  #search {{
    background: #1c2129;
    border: 1px solid #353c4a;
    color: #e8e8ec;
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 13px;
    width: 180px;
  }}
  #network {{
    width: 100vw;
    height: calc(100vh - 110px);
  }}
</style>
</head>
<body>

<div id="header">
  <h1>Growing Brain — Network Visualizer</h1>
  <div id="stats">
    <span><b>{total_neurons}</b> neurons</span>
    <span><b>{external_edges}</b> taught links</span>
    <span><b>{internal_edges}</b> self-discovered links</span>
    <span><b>{experience_edges}</b> experience edges</span>
    <span id="generated-at" style="color:#5b6577;">generated {generated_at}</span>
  </div>
  <input id="search" type="text" placeholder="Find a neuron...">
</div>

<div id="legend">
  <div class="legend-item"><span class="swatch" style="background: rgb(70,130,220);"></span> low importance</div>
  <div class="legend-item"><span class="swatch" style="background: rgb(235,90,60);"></span> high importance (hub)</div>
  <div class="legend-item"><span class="line-solid"></span> taught (external)</div>
  <div class="legend-item"><span class="line-dashed"></span> self-discovered (internal)</div>
  <div class="legend-item"><span class="line-experience"></span> experience (event)</div>
  <div class="legend-item">
    <label style="display:flex; align-items:center; gap:5px; cursor:pointer;">
      <input type="checkbox" id="toggle-experiences" checked>
      show experiences
    </label>
  </div>
  <div class="legend-item" style="color:#6c7585;">Drag nodes • scroll to zoom • search highlights connections</div>
</div>

<div id="network"></div>

<script>
  const nodesData = new vis.DataSet({nodes_json});
  const edgesData = new vis.DataSet({edges_json});

  const container = document.getElementById("network");
  const data = {{ nodes: nodesData, edges: edgesData }};

  const options = {{
    nodes: {{
      shape: "dot",
      font: {{ color: "#e8e8ec", size: 13, face: "Segoe UI" }},
      borderWidth: 1,
      borderWidthSelected: 3,
    }},
    edges: {{
      smooth: {{ type: "continuous" }},
      arrows: {{ to: {{ enabled: true, scaleFactor: 0.4 }} }},
      width: 1,
    }},
    physics: {{
      solver: "forceAtlas2Based",
      forceAtlas2Based: {{
        gravitationalConstant: -60,
        centralGravity: 0.008,
        springLength: 110,
        springConstant: 0.06,
        damping: 0.4,
        avoidOverlap: 0.6,
      }},
      stabilization: {{ iterations: 250 }},
    }},
    interaction: {{
      hover: true,
      tooltipDelay: 120,
      navigationButtons: true,
      keyboard: true,
    }},
  }};

  const network = new vis.Network(container, data, options);

  // ---- experience layer toggle ----
  // edges already have stable ids assigned in Python, so toggling
  // is just hide/show by edgeType, no rebuilding needed.
  const experienceEdgeIds = edgesData.get()
    .filter(e => e.edgeType === "experience")
    .map(e => e.id);

  const toggleExperiences = document.getElementById("toggle-experiences");

  toggleExperiences.addEventListener("change", function () {{
    edgesData.update(experienceEdgeIds.map(id => ({{
      id: id,
      hidden: !this.checked,
    }})));
  }});

  // ---- search: highlight the node + its direct neighbors, dim everything else ----
  const searchBox = document.getElementById("search");

  const allNodeIds = nodesData.getIds();
  const allEdgeObjs = edgesData.get();

  function clearHighlight() {{
    nodesData.update(nodesData.get().map(n => ({{
      id: n.id,
      opacity: 1,
      font: {{ color: "#e8e8ec" }},
    }})));

    edgesData.update(edgesData.get().map(e => ({{
      id: e.id,
      color: {{ ...e.color, opacity: e.baseOpacity }},
      width: 1,
    }})));
  }}

  function highlightNode(centerId) {{
    const neighborIds = new Set([centerId]);
    const litEdgeIds = [];

    edgesData.get().forEach(e => {{
      if (e.from === centerId || e.to === centerId) {{
        neighborIds.add(e.from);
        neighborIds.add(e.to);
        litEdgeIds.push(e.id);
      }}
    }});

    nodesData.update(nodesData.get().map(n => ({{
      id: n.id,
      opacity: neighborIds.has(n.id) ? 1 : 0.12,
      font: {{ color: neighborIds.has(n.id) ? "#ffffff" : "#3a3f4a" }},
    }})));

    edgesData.update(edgesData.get().map(e => {{
      const isLit = litEdgeIds.includes(e.id);
      return {{
        id: e.id,
        color: {{ ...e.color, opacity: isLit ? Math.min(1, e.baseOpacity + 0.3) : 0.04 }},
        width: isLit ? 2.5 : 1,
      }};
    }}));

    network.focus(centerId, {{ scale: 1.3, animation: true }});
    network.selectNodes([centerId]);
  }}

  searchBox.addEventListener("input", function () {{
    const query = this.value.trim().toLowerCase();

    if (!query) {{
      clearHighlight();
      return;
    }}

    const match = nodesData.get().find(n => n.id.toLowerCase() === query);

    if (match) {{
      highlightNode(match.id);
    }} else {{
      clearHighlight();
    }}
  }});

  // clicking a node also highlights its neighborhood, same as search
  network.on("click", function (params) {{
    if (params.nodes.length > 0) {{
      searchBox.value = params.nodes[0];
      highlightNode(params.nodes[0]);
    }} else {{
      searchBox.value = "";
      clearHighlight();
    }}
  }});
</script>

</body>
</html>
"""

    return html


def main():

    print("Reading neurons from memory folder...")

    neurons = load_all_neurons(MEMORY_DIR)

    if not neurons:

        print("Nothing to visualize. Train the brain first (run trainer.py).")
        return

    print(f"Loaded {len(neurons)} neuron(s).")

    experiences = load_all_experiences(MEMORY_DIR)

    if experiences:

        print(f"Loaded {len(experiences)} experience(s).")

    nodes, edges = build_graph_data(neurons, experiences=experiences)

    print(f"Built graph: {len(nodes)} nodes, {len(edges)} edges.")

    html = build_html(nodes, edges)

    with open(OUTPUT_FILE, "w") as f:

        f.write(html)

    print(f"Saved visualization to '{OUTPUT_FILE}'. Open it in a browser to explore.")


if __name__ == "__main__":

    main()
