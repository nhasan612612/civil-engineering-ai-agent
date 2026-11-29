import io
import json
import re
from typing import Any, Dict, List, Optional

import ezdxf
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, Field, ValidationError, field_validator

st.set_page_config(page_title="Civil Engineering AI Agent", page_icon="🏗️", layout="wide")

# ----------------------------
# Project specification schema
# ----------------------------
class ProjectSpec(BaseModel):
    project_type: str = "building"
    title: str = "Preliminary Civil Engineering Plan"
    units: str = "ft"
    width: float = Field(default=40, gt=0)
    depth: float = Field(default=60, gt=0)
    floors: int = Field(default=1, ge=1, le=10)
    bedrooms: int = Field(default=3, ge=0, le=20)
    bathrooms: int = Field(default=2, ge=0, le=20)
    parking_spaces: int = Field(default=1, ge=0, le=20)
    rooms: List[str] = Field(default_factory=lambda: ["Living", "Kitchen", "Bedroom 1", "Bedroom 2", "Bedroom 3", "Bathroom"])
    notes: List[str] = Field(default_factory=list)

    @field_validator("project_type")
    @classmethod
    def valid_type(cls, value):
        allowed = {"building", "site", "road", "structural"}
        value = value.lower().strip()
        if value not in allowed:
            raise ValueError(f"project_type must be one of {sorted(allowed)}")
        return value


def extract_number(pattern: str, text: str, default: float) -> float:
    m = re.search(pattern, text, re.I)
    return float(m.group(1)) if m else default


def parse_prompt(prompt: str, project_type: str, width: float, depth: float,
                 floors: int, bedrooms: int, bathrooms: int, parking: int) -> ProjectSpec:
    """Deterministic starter parser. Replace/augment with an LLM for robust interpretation."""
    w = extract_number(r"(\d+(?:\.\d+)?)\s*(?:ft|feet|foot|m)\s*(?:x|by)\s*\d", prompt, width)
    d_match = re.search(r"\d+(?:\.\d+)?\s*(?:ft|feet|foot|m)\s*(?:x|by)\s*(\d+(?:\.\d+)?)", prompt, re.I)
    d = float(d_match.group(1)) if d_match else depth
    beds = int(extract_number(r"(\d+)\s*(?:bedrooms?|beds?)", prompt, bedrooms))
    baths = int(extract_number(r"(\d+)\s*(?:bathrooms?|baths?)", prompt, bathrooms))
    floors_n = int(extract_number(r"(\d+)\s*(?:stories|storeys|floors?)", prompt, floors))
    parks = int(extract_number(r"(\d+)\s*(?:cars?|parking spaces?)", prompt, parking))

    lower = prompt.lower()
    room_names = []
    for name, keys in [
        ("Living", ["living", "lounge"]), ("Kitchen", ["kitchen"]),
        ("Dining", ["dining"]), ("Bedroom", ["bedroom", "bed"]),
        ("Bathroom", ["bathroom", "bath"]), ("Office", ["office", "study"]),
        ("Garage", ["garage"]), ("Stair", ["stair"])
    ]:
        if any(k in lower for k in keys):
            room_names.append(name)
    if not room_names:
        room_names = ["Living", "Kitchen", "Bedroom", "Bathroom"]
    # Expand bedroom count into individually labelled spaces.
    rooms = [r for r in room_names if r != "Bedroom"]
    rooms += [f"Bedroom {i+1}" for i in range(beds)]
    if not any("Bathroom" in r for r in rooms) and baths:
        rooms += [f"Bathroom {i+1}" for i in range(baths)]
    return ProjectSpec(
        project_type=project_type, title="AI-generated preliminary " + project_type + " plan",
        width=w, depth=d, floors=floors_n, bedrooms=beds, bathrooms=baths,
        parking_spaces=parks, rooms=rooms,
        notes=["Dimensions inferred from prompt where possible; review all assumptions."]
    )


def room_layout(spec: ProjectSpec) -> List[Dict[str, Any]]:
    """Simple schematic room packing; not an architectural design algorithm."""
    names = spec.rooms or ["Open area"]
    cols = 2 if len(names) <= 6 else 3
    rows = int(np.ceil(len(names) / cols))
    cell_w = spec.width / cols
    cell_d = spec.depth / rows
    result = []
    for i, name in enumerate(names):
        row, col = divmod(i, cols)
        x0 = col * cell_w
        y0 = spec.depth - (row + 1) * cell_d
        # Leave a small internal gap to make room boundaries visually distinct.
        gap = min(spec.width, spec.depth) * 0.006
        result.append({
            "name": name, "x": x0 + gap, "y": y0 + gap,
            "w": max(0.1, cell_w - 2 * gap), "h": max(0.1, cell_d - 2 * gap)
        })
    return result


def make_figure(spec: ProjectSpec, rooms: List[Dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    # Site/building perimeter
    fig.add_shape(type="rect", x0=0, y0=0, x1=spec.width, y1=spec.depth,
                  line=dict(color="#111827", width=4), fillcolor="rgba(255,255,255,0)")
    for r in rooms:
        fig.add_shape(type="rect", x0=r["x"], y0=r["y"], x1=r["x"]+r["w"], y1=r["y"]+r["h"],
                      line=dict(color="#2563eb", width=2), fillcolor="rgba(59,130,246,0.10)")
        fig.add_annotation(x=r["x"]+r["w"]/2, y=r["y"]+r["h"]/2,
                           text=f'{r["name"]}<br>{r["w"]:.1f} × {r["h"]:.1f} {spec.units}',
                           showarrow=False, font=dict(size=11, color="#111827"))
    # Simple conceptual structural grid for structural/site/building projects
    if spec.project_type in ("building", "structural"):
        nx, ny = 3, 4
        for i in range(1, nx):
            x = spec.width*i/nx
            fig.add_shape(type="line", x0=x, y0=0, x1=x, y1=spec.depth,
                          line=dict(color="#9ca3af", width=1, dash="dot"))
        for j in range(1, ny):
            y = spec.depth*j/ny
            fig.add_shape(type="line", x0=0, y0=y, x1=spec.width, y1=y,
                          line=dict(color="#9ca3af", width=1, dash="dot"))
    fig.update_layout(
        title=spec.title, template="plotly_white", height=650,
        xaxis_title=f"Width ({spec.units})", yaxis_title=f"Depth ({spec.units})",
        xaxis=dict(range=[-spec.width*.05, spec.width*1.05], scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-spec.depth*.05, spec.depth*1.05]),
        margin=dict(l=30, r=20, t=60, b=40), showlegend=False
    )
    return fig


def validate_plan(spec: ProjectSpec, rooms: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    checks = []
    checks.append({"status": "PASS", "check": "Positive overall dimensions", "detail": f"{spec.width:g} × {spec.depth:g} {spec.units}"})
    if len(rooms) == 0:
        checks.append({"status": "FAIL", "check": "Room generation", "detail": "No rooms were generated."})
    else:
        checks.append({"status": "PASS", "check": "Room geometry generated", "detail": f"{len(rooms)} schematic spaces generated."})
    outside = [r["name"] for r in rooms if r["x"] < 0 or r["y"] < 0 or r["x"]+r["w"] > spec.width+1e-6 or r["y"]+r["h"] > spec.depth+1e-6]
    checks.append({"status": "PASS" if not outside else "FAIL", "check": "Rooms inside perimeter",
                   "detail": "All schematic spaces are inside perimeter." if not outside else ", ".join(outside)})
    checks.append({"status": "NOT CHECKED", "check": "Building code compliance",
                   "detail": "Requires jurisdiction, occupancy, adopted code edition, site data, and professional review."})
    checks.append({"status": "NOT CHECKED", "check": "Structural safety",
                   "detail": "No member sizing, load analysis, connection design, foundation design, or geotechnical verification performed."})
    return checks


def export_dxf(spec: ProjectSpec, rooms: List[Dict[str, Any]]) -> bytes:
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    layers = [
        ("SITE_BOUNDARY", 7), ("WALLS", 5), ("ROOM_TEXT", 2),
        ("GRID", 8), ("DIMENSIONS", 3)
    ]
    for name, color in layers:
        if name not in doc.layers:
            doc.layers.new(name, dxfattribs={"color": color})
    # Outer boundary
    msp.add_lwpolyline([(0,0), (spec.width,0), (spec.width,spec.depth),
                        (0,spec.depth), (0,0)], dxfattribs={"layer":"SITE_BOUNDARY", "closed":True})
    for r in rooms:
        msp.add_lwpolyline([(r["x"],r["y"]), (r["x"]+r["w"],r["y"]),
                            (r["x"]+r["w"],r["y"]+r["h"]), (r["x"],r["y"]+r["h"])],
                           dxfattribs={"layer":"WALLS", "closed":True})
        msp.add_mtext(f'{r["name"]}\\P{r["w"]:.1f} x {r["h"]:.1f} {spec.units}',
                      dxfattribs={"layer":"ROOM_TEXT", "char_height": min(spec.width,spec.depth)*0.025,
                                  "insert": (r["x"]+r["w"]*.12, r["y"]+r["h"]*.55),
                                  "width": r["w"]*.8})
    if spec.project_type in ("building", "structural"):
        for i in range(1,3):
            x=spec.width*i/3
            msp.add_line((x,0),(x,spec.depth),dxfattribs={"layer":"GRID"})
        for j in range(1,4):
            y=spec.depth*j/4
            msp.add_line((0,y),(spec.width,y),dxfattribs={"layer":"GRID"})
    msp.add_text(f"{spec.title} | PRELIMINARY | Units: {spec.units}",
                 dxfattribs={"height": min(spec.width,spec.depth)*0.035,
                             "insert": (0, spec.depth + spec.depth*0.08),
                             "layer":"ROOM_TEXT"})
    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")


# ----------------------------
# User interface
# ----------------------------
st.title("🏗️ AI Civil Engineering Design Agent")
st.caption("Natural-language project brief → preliminary drawing → validation → DXF export")

with st.sidebar:
    st.header("Project settings")
    project_type = st.selectbox("Project category", ["building", "structural", "site", "road"])
    units = st.selectbox("Units", ["ft", "m"])
    width = st.number_input(f"Site / plan width ({units})", min_value=1.0, value=40.0, step=1.0)
    depth = st.number_input(f"Site / plan depth ({units})", min_value=1.0, value=60.0, step=1.0)
    floors = st.number_input("Number of floors", min_value=1, max_value=10, value=2)
    bedrooms = st.number_input("Bedrooms", min_value=0, max_value=20, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=0, max_value=20, value=2)
    parking = st.number_input("Parking spaces", min_value=0, max_value=20, value=2)

prompt = st.text_area(
    "Describe your project",
    value="Design a two-story residential building on a 40 ft by 60 ft plot with 3 bedrooms, 2 bathrooms, a living room, kitchen, dining room, and parking for 2 cars.",
    height=120,
    help="Include project type, dimensions, rooms/spaces, location, and special requirements."
)

col_a, col_b = st.columns([1, 1])
with col_a:
    generate = st.button("Generate preliminary plan", type="primary", use_container_width=True)
with col_b:
    st.button("Reset session", use_container_width=True, on_click=lambda: st.session_state.clear())

if generate or "spec_json" not in st.session_state:
    try:
        spec = parse_prompt(prompt, project_type, width, depth, floors, bedrooms, bathrooms, parking)
        spec.units = units
        st.session_state["spec_json"] = spec.model_dump()
        st.session_state["prompt"] = prompt
    except (ValidationError, ValueError) as exc:
        st.error(f"Could not interpret project: {exc}")

if "spec_json" in st.session_state:
    spec = ProjectSpec(**st.session_state["spec_json"])
    rooms = room_layout(spec)
    checks = validate_plan(spec, rooms)

    st.subheader("Generated drawing")
    st.info("This is a schematic space-allocation demonstration, not a permit-ready architectural or engineering plan.")
    fig = make_figure(spec, rooms)
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Project specification")
        st.json(spec.model_dump())
        st.subheader("Generated spaces")
        st.dataframe([{"Space":r["name"], "Width":round(r["w"],2), "Depth":round(r["h"],2),
                       "Area":round(r["w"]*r["h"],2), "Units":spec.units} for r in rooms],
                     use_container_width=True, hide_index=True)
    with right:
        st.subheader("Automated checks")
        for item in checks:
            if item["status"] == "PASS":
                st.success(f'{item["status"]}: {item["check"]} — {item["detail"]}')
            elif item["status"] == "FAIL":
                st.error(f'{item["status"]}: {item["check"]} — {item["detail"]}')
            else:
                st.warning(f'{item["status"]}: {item["check"]} — {item["detail"]}')

    dxf_bytes = export_dxf(spec, rooms)
    st.download_button("⬇️ Download CAD drawing (.dxf)", data=dxf_bytes,
                       file_name="preliminary_civil_engineering_plan.dxf",
                       mime="application/dxf", type="primary")
    report = {
        "project": spec.model_dump(),
        "spaces": rooms,
        "automated_checks": checks,
        "limitations": [
            "Schematic layout only; no construction details.",
            "No code compliance certification.",
            "No structural, geotechnical, drainage, fire, or accessibility design verification.",
            "A qualified local professional must review before permitting or construction."
        ]
    }
    st.download_button("Download project report (.json)", data=json.dumps(report, indent=2),
                       file_name="engineering_project_report.json", mime="application/json")

st.divider()
st.caption("Prototype notice: The prompt parser currently uses simple pattern matching. It does not yet use an LLM. Generated layouts are illustrative and must not be used for construction.")
