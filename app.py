import io
import json
import re
from typing import Any, Dict, List

import ezdxf
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, Field, field_validator

st.set_page_config(page_title="Civil Engineering AI Agent", page_icon="🏗️", layout="wide")

# ----------------------------
# Project specification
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
        gap = min(spec.width, spec.depth) * 0.006
        result.append({
            "name": name, "x": x0 + gap, "y": y0 + gap,
            "w": max(0.1, cell_w - 2 * gap), "h": max(0.1, cell_d - 2 * gap)
        })
    return result


def make_2d_figure(spec: ProjectSpec, rooms: List[Dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, y0=0, x1=spec.width, y1=spec.depth,
                  line=dict(color="#111827", width=4), fillcolor="rgba(255,255,255,0)")
    for r in rooms:
        fig.add_shape(type="rect", x0=r["x"], y0=r["y"], x1=r["x"]+r["w"], y1=r["y"]+r["h"],
                      line=dict(color="#2563eb", width=2), fillcolor="rgba(59,130,246,0.10)")
        fig.add_annotation(x=r["x"]+r["w"]/2, y=r["y"]+r["h"]/2,
                           text=f'{r["name"]}<br>{r["w"]:.1f} × {r["h"]:.1f} {spec.units}',
                           showarrow=False, font=dict(size=11, color="#111827"))
    if spec.project_type in ("building", "structural"):
        for i in range(1, 3):
            x = spec.width*i/3
            fig.add_shape(type="line", x0=x, y0=0, x1=x, y1=spec.depth,
                          line=dict(color="#9ca3af", width=1, dash="dot"))
        for j in range(1, 4):
            y = spec.depth*j/4
            fig.add_shape(type="line", x0=0, y0=y, x1=spec.width, y1=y,
                          line=dict(color="#9ca3af", width=1, dash="dot"))
    fig.update_layout(
        title=spec.title + " — 2D plan", template="plotly_white", height=650,
        xaxis_title=f"Width ({spec.units})", yaxis_title=f"Depth ({spec.units})",
        xaxis=dict(range=[-spec.width*.05, spec.width*1.05], scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-spec.depth*.05, spec.depth*1.05]),
        margin=dict(l=30, r=20, t=60, b=40), showlegend=False
    )
    return fig



def add_box(fig, x0, y0, z0, x1, y1, z1, color, opacity=1.0, name=None,
            line_color=None):
    """Add an axis-aligned 3D box as a Plotly mesh."""
    vertices = [
        (x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
        (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)
    ]
    faces = [
        (0,1,2),(0,2,3),(4,6,5),(4,7,6),
        (0,4,5),(0,5,1),(1,5,6),(1,6,2),
        (2,6,7),(2,7,3),(3,7,4),(3,4,0)
    ]
    fig.add_trace(go.Mesh3d(
        x=[v[0] for v in vertices], y=[v[1] for v in vertices], z=[v[2] for v in vertices],
        i=[f[0] for f in faces], j=[f[1] for f in faces], k=[f[2] for f in faces],
        color=color, opacity=opacity, flatshading=True, name=name or "3D element",
        showscale=False, lighting=dict(ambient=0.65, diffuse=0.75, specular=0.25, roughness=0.8),
        lightposition=dict(x=100, y=200, z=300),
        hovertemplate=f"{name or 'Element'}<extra></extra>"
    ))


def add_cylinder(fig, cx, cy, z0, radius, height, color, name="Fixture", segments=18):
    """Add a vertical cylinder for furniture/fixtures such as table legs or toilet bowls."""
    theta = np.linspace(0, 2*np.pi, segments, endpoint=False)
    xs = list(cx + radius*np.cos(theta))
    ys = list(cy + radius*np.sin(theta))
    xs2, ys2 = xs + [cx], ys + [cy]
    # Side surface as a triangulated mesh
    x = xs + xs + [cx, cx]
    y = ys + ys + [cy, cy]
    z = [z0]*segments + [z0+height]*segments + [z0, z0+height]
    ii, jj, kk = [], [], []
    for i in range(segments):
        j = (i+1) % segments
        ii.extend([i, i, segments+i])
        jj.extend([j, segments+j, segments+j])
        kk.extend([segments+j, segments+i, j])
    fig.add_trace(go.Mesh3d(x=x, y=y, z=z, i=ii, j=jj, k=kk,
                            color=color, opacity=1, name=name, showscale=False,
                            hovertemplate=f"{name}<extra></extra>"))


def add_furniture(fig, room, z, floor_height, units):
    """Place recognizable schematic furniture according to room label."""
    x, y, w, h = room["x"], room["y"], room["w"], room["h"]
    label = room["name"].lower()
    # Keep furniture inset from room boundaries.
    margin = min(w, h) * 0.10
    ix, iy = x + margin, y + margin
    iw, ih = max(w - 2*margin, 0.2), max(h - 2*margin, 0.2)
    base = z + 0.03
    scale = min(w, h)
    if "bedroom" in label or "bed" in label:
        # Bed frame, mattress, pillows, headboard and bedside tables.
        bw, bl = iw*0.58, ih*0.68
        bx, by = ix + (iw-bw)/2, iy + ih*0.10
        add_box(fig,bx,by,base,bx+bw,by+bl,base+0.22*scale,"#8b5e3c",1,"Bed frame")
        add_box(fig,bx+0.04*scale,by+0.04*scale,base+0.22*scale,
                bx+bw-0.04*scale,by+bl-0.04*scale,base+0.42*scale,"#f3eee5",1,"Mattress")
        add_box(fig,bx+0.06*scale,by+bl*0.72,base+0.43*scale,
                bx+bw*0.46,by+bl*0.92,base+0.52*scale,"#ffffff",1,"Pillow")
        add_box(fig,bx+bw*0.54,by+bl*0.72,base+0.43*scale,
                bx+bw-0.06*scale,by+bl*0.92,base+0.52*scale,"#ffffff",1,"Pillow")
        add_box(fig,bx-0.08*scale,by+bl*0.78,base,
                bx+bw+0.08*scale,by+bl*0.84,base+0.75*scale,"#70452c",1,"Headboard")
        for tx in [bx-0.18*scale,bx+bw+0.04*scale]:
            add_box(fig,tx,by+bl*0.72,base,tx+0.13*scale,by+bl*0.94,base+0.30*scale,
                    "#a87950",1,"Bedside table")
        # Wardrobe
        add_box(fig,x+w*0.76,y+h*0.12,base,x+w*0.91,y+h*0.48,base+0.78*scale,
                "#b18a63",1,"Wardrobe")
    elif "living" in label or "lounge" in label:
        # Sofa with seat, back and arms; coffee table and TV console.
        sx, sy = ix, iy+ih*0.58
        sw, sd = iw*0.72, ih*0.22
        add_box(fig,sx,sy,base,sx+sw,sy+sd,base+0.22*scale,"#647b8e",1,"Sofa seat")
        add_box(fig,sx,sy+sd*0.72,base+0.18*scale,sx+sw,sy+sd,base+0.78*scale,
                "#526b80",1,"Sofa back")
        add_box(fig,sx-0.04*scale,sy,base+0.15*scale,sx+0.08*scale,sy+sd,base+0.58*scale,
                "#526b80",1,"Sofa arm")
        add_box(fig,sx+sw-0.08*scale,sy,base+0.15*scale,sx+sw+0.04*scale,sy+sd,base+0.58*scale,
                "#526b80",1,"Sofa arm")
        tx, ty = ix+iw*0.28, iy+ih*0.18
        add_box(fig,tx,ty,base,tx+iw*0.38,ty+ih*0.16,base+0.16*scale,"#9a6b43",1,"Coffee table")
        add_box(fig,x+w*0.08,y+h*0.08,base,x+w*0.62,y+h*0.14,base+0.42*scale,
                "#4b3b32",1,"TV console")
        add_box(fig,x+w*0.25,y+h*0.145,base+0.42*scale,x+w*0.49,y+h*0.16,base+0.85*scale,
                "#20252b",1,"Television")
    elif "kitchen" in label:
        # L-shaped counters, sink and cooktop.
        thick = max(scale*0.12, 0.06)
        add_box(fig,x+w*0.08,y+h*0.10,base,x+w*0.88,y+h*0.10+thick,base+0.34*scale,
                "#b8b2a8",1,"Kitchen counter")
        add_box(fig,x+w*0.08,y+h*0.10,base,x+w*0.08+thick,y+h*0.82,base+0.34*scale,
                "#b8b2a8",1,"Kitchen counter")
        add_box(fig,x+w*0.48,y+h*0.12,base+0.35*scale,x+w*0.70,y+h*0.20,base+0.37*scale,
                "#6b8795",1,"Sink")
        for q in range(4):
            cx=x+w*0.72+(q%2)*w*0.07
            cy=y+h*0.48+(q//2)*h*0.13
            add_cylinder(fig,cx,cy,base+0.35*scale,scale*0.035,0.025*scale,"#30343b","Cooktop burner")
        add_box(fig,x+w*0.40,y+h*0.48,base,x+w*0.78,y+h*0.76,base+0.30*scale,
                "#8d735b",1,"Kitchen island")
    elif "bath" in label or "toilet" in label:
        # Bathtub, toilet and vanity basin.
        add_box(fig,x+w*0.08,y+h*0.58,base,x+w*0.58,y+h*0.88,base+0.30*scale,
                "#f5f5f2",1,"Bathtub")
        add_box(fig,x+w*0.67,y+h*0.58,base,x+w*0.86,y+h*0.76,base+0.32*scale,
                "#f1f1ed",1,"Bathroom vanity")
        add_cylinder(fig,x+w*0.77,y+h*0.45,base,scale*0.10,scale*0.28,"#f7f7f4","Toilet base")
        add_box(fig,x+w*0.68,y+h*0.48,base+0.27*scale,x+w*0.86,y+h*0.60,base+0.38*scale,
                "#ffffff",1,"Toilet tank")
    elif "dining" in label:
        # Dining table and four chairs.
        tx, ty = x+w*0.30, y+h*0.34
        tw, td = w*0.42, h*0.30
        add_box(fig,tx,ty,base+0.30*scale,tx+tw,ty+td,base+0.38*scale,"#9a6b43",1,"Dining table")
        for px,py in [(tx+tw*0.15,ty-td*0.30),(tx+tw*0.70,ty-td*0.30),
                      (tx+tw*0.15,ty+td*1.05),(tx+tw*0.70,ty+td*1.05)]:
            add_box(fig,px,py,base,px+tw*0.18,py+td*0.22,base+0.28*scale,
                    "#806044",1,"Dining chair")
    elif "office" in label or "study" in label:
        add_box(fig,x+w*0.18,y+h*0.58,base,x+w*0.78,y+h*0.78,base+0.36*scale,
                "#956b49",1,"Office desk")
        add_box(fig,x+w*0.36,y+h*0.42,base,x+w*0.63,y+h*0.55,base+0.48*scale,
                "#4d6475",1,"Office chair")
        add_box(fig,x+w*0.30,y+h*0.79,base+0.37*scale,x+w*0.62,y+h*0.81,base+0.62*scale,
                "#222831",1,"Computer monitor")
    elif "garage" in label or "parking" in label:
        # Simplified car body and roof.
        cx, cy = x+w*0.18, y+h*0.25
        add_box(fig,cx,cy,base,cx+w*0.62,cy+h*0.48,base+0.28*scale,
                "#64748b",1,"Car body")
        add_box(fig,cx+w*0.16,cy+h*0.10,base+0.28*scale,
                cx+w*0.49,cy+h*0.40,base+0.58*scale,"#9db8c8",0.9,"Car cabin")
        for wx in [cx+w*0.12,cx+w*0.52]:
            for wy in [cy+h*0.06,cy+h*0.37]:
                add_cylinder(fig,wx,wy,base-scale*0.04,scale*0.07,scale*0.08,"#252525","Car wheel")


def make_3d_figure(spec: ProjectSpec, rooms: List[Dict[str, Any]], floor_height: float) -> go.Figure:
    fig = go.Figure()
    total_h = spec.floors * floor_height
    wall_h = floor_height * 0.88
    wall_t = min(spec.width, spec.depth) * 0.012

    # Ground/site plane
    add_box(fig, -spec.width*0.04, -spec.depth*0.04, -0.18,
            spec.width*1.04, spec.depth*1.04, 0, "#b8c2b0", 1, "Ground / site")

    for floor in range(spec.floors):
        z0 = floor * floor_height
        # Floor slab and room floor finishes
        add_box(fig, 0, 0, z0, spec.width, spec.depth, z0+0.12,
                "#c9c3b8", 1, f"Floor slab {floor+1}")
        for idx, r in enumerate(rooms):
            palette = ["#e8dfcf", "#ded8cb", "#e5e1d7", "#d9e0dc"]
            add_box(fig, r["x"], r["y"], z0+0.12, r["x"]+r["w"], r["y"]+r["h"], z0+0.15,
                    palette[idx % len(palette)], 1, f'{r["name"]} floor finish')
            add_furniture(fig, r, z0+0.15, floor_height, spec.units)

            # Room partition walls: back and side segments, kept below ceiling for visibility.
            # Use short wall segments so the model reads as an open-top dollhouse.
            x0,y0,w,h = r["x"],r["y"],r["w"],r["h"]
            add_box(fig,x0,y0,z0+0.15,x0+w,y0+wall_t,z0+wall_h,
                    "#eee9df",0.92,f'{r["name"]} wall')
            add_box(fig,x0,y0,z0+0.15,x0+wall_t,y0+h,z0+wall_h,
                    "#e4ded3",0.92,f'{r["name"]} wall')
            # Window opening represented by a blue glazed panel on outer-facing wall.
            if x0 + w >= spec.width*0.94:
                wy = y0 + h*0.25
                add_box(fig,x0+w-wall_t*0.6,wy,z0+floor_height*0.35,
                        x0+w,wy+h*0.38,z0+floor_height*0.70,"#79c8e8",0.78,"Glazed window")
                add_box(fig,x0+w-wall_t,wy,z0+floor_height*0.33,
                        x0+w+wall_t*0.25,wy+wall_t,z0+floor_height*0.73,"#ffffff",1,"Window frame")
            elif y0 <= spec.depth*0.06:
                wx = x0 + w*0.28
                add_box(fig,wx,y0,z0+floor_height*0.35,
                        wx+w*0.38,y0+wall_t,z0+floor_height*0.70,"#79c8e8",0.78,"Glazed window")
                add_box(fig,wx,y0-wall_t*0.25,z0+floor_height*0.33,
                        wx+wall_t,y0+wall_t,z0+floor_height*0.73,"#ffffff",1,"Window frame")

        # Outer perimeter walls, split into visible wall runs.
        add_box(fig,0,0,z0+0.15,spec.width,wall_t,z0+wall_h,"#e8e3da",0.92,"Exterior wall")
        add_box(fig,0,0,z0+0.15,wall_t,spec.depth,z0+wall_h,"#e0dbd2",0.92,"Exterior wall")
        add_box(fig,spec.width-wall_t,0,z0+0.15,spec.width,spec.depth,z0+wall_h,
                "#e8e3da",0.92,"Exterior wall")
        add_box(fig,0,spec.depth-wall_t,z0+0.15,spec.width,spec.depth,z0+wall_h,
                "#e0dbd2",0.92,"Exterior wall")

    # Floor level markers and overall outline.
    for floor in range(spec.floors+1):
        z = floor*floor_height
        fig.add_trace(go.Scatter3d(
            x=[0,spec.width,spec.width,0,0], y=[0,0,spec.depth,spec.depth,0],
            z=[z]*5, mode="lines", line=dict(color="#555b63",width=3),
            showlegend=False, hoverinfo="skip"
        ))

    fig.update_layout(
        title=f"{spec.title} — furnished conceptual 3D view",
        template="plotly_white", height=760,
        scene=dict(
            xaxis_title=f"Width ({spec.units})", yaxis_title=f"Depth ({spec.units})",
            zaxis_title=f"Height ({spec.units})",
            aspectmode="data",
            camera=dict(eye=dict(x=1.7,y=1.7,z=1.35)),
            bgcolor="#f4f6f8"
        ),
        margin=dict(l=0,r=0,t=60,b=0),
        legend=dict(orientation="h")
    )
    return fig


def validate_plan(spec: ProjectSpec, rooms: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    checks = [
        {"status": "PASS", "check": "Positive overall dimensions", "detail": f"{spec.width:g} × {spec.depth:g} {spec.units}"},
        {"status": "PASS" if rooms else "FAIL", "check": "Room geometry generated",
         "detail": f"{len(rooms)} schematic spaces generated." if rooms else "No spaces generated."}
    ]
    outside = [r["name"] for r in rooms if r["x"] < 0 or r["y"] < 0 or r["x"]+r["w"] > spec.width+1e-6 or r["y"]+r["h"] > spec.depth+1e-6]
    checks.append({"status": "PASS" if not outside else "FAIL", "check": "Rooms inside perimeter",
                   "detail": "All schematic spaces are inside perimeter." if not outside else ", ".join(outside)})
    checks.append({"status": "NOT CHECKED", "check": "Building code compliance",
                   "detail": "Requires jurisdiction, adopted code edition, occupancy, site data, and professional review."})
    checks.append({"status": "NOT CHECKED", "check": "Structural safety",
                   "detail": "No member sizing, load analysis, connection design, foundation design, or geotechnical verification performed."})
    return checks


def export_dxf(spec: ProjectSpec, rooms: List[Dict[str, Any]]) -> bytes:
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    for name, color in [("SITE_BOUNDARY",7),("WALLS",5),("ROOM_TEXT",2),("GRID",8)]:
        if name not in doc.layers:
            doc.layers.new(name, dxfattribs={"color":color})
    msp.add_lwpolyline([(0,0),(spec.width,0),(spec.width,spec.depth),(0,spec.depth),(0,0)],
                       dxfattribs={"layer":"SITE_BOUNDARY","closed":True})
    for r in rooms:
        msp.add_lwpolyline([(r["x"],r["y"]),(r["x"]+r["w"],r["y"]),
                            (r["x"]+r["w"],r["y"]+r["h"]),(r["x"],r["y"]+r["h"])],
                           dxfattribs={"layer":"WALLS","closed":True})
        msp.add_mtext(f'{r["name"]}\\P{r["w"]:.1f} x {r["h"]:.1f} {spec.units}',
                      dxfattribs={"layer":"ROOM_TEXT","char_height":min(spec.width,spec.depth)*0.025,
                                  "insert":(r["x"]+r["w"]*.12,r["y"]+r["h"]*.55),"width":r["w"]*.8})
    if spec.project_type in ("building","structural"):
        for i in range(1,3):
            x=spec.width*i/3
            msp.add_line((x,0),(x,spec.depth),dxfattribs={"layer":"GRID"})
        for j in range(1,4):
            y=spec.depth*j/4
            msp.add_line((0,y),(spec.width,y),dxfattribs={"layer":"GRID"})
    msp.add_text(f"{spec.title} | PRELIMINARY | Units: {spec.units}",
                 dxfattribs={"height":min(spec.width,spec.depth)*0.035,
                             "insert":(0,spec.depth+spec.depth*0.08),"layer":"ROOM_TEXT"})
    stream=io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")


# ----------------------------
# Streamlit interface
# ----------------------------
st.title("🏗️ AI Civil Engineering Design Agent")
st.caption("Describe a project → generate a preliminary 2D plan and conceptual 3D view → validate → export CAD")

with st.sidebar:
    st.header("Project settings")
    project_type = st.selectbox("Project category", ["building", "structural", "site", "road"])
    units = st.selectbox("Units", ["ft", "m"])
    width = st.number_input(f"Site / plan width ({units})", min_value=1.0, value=40.0, step=1.0)
    depth = st.number_input(f"Site / plan depth ({units})", min_value=1.0, value=60.0, step=1.0)
    floors = st.number_input("Number of floors", min_value=1, max_value=10, value=2)
    floor_height = st.number_input(f"Floor-to-floor height ({units})", min_value=2.0, value=10.0, step=0.5)
    bedrooms = st.number_input("Bedrooms", min_value=0, max_value=20, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=0, max_value=20, value=2)
    parking = st.number_input("Parking spaces", min_value=0, max_value=20, value=2)

prompt = st.text_area(
    "Describe your project",
    value="Design a two-story residential building on a 40 ft by 60 ft plot with 3 bedrooms, 2 bathrooms, a living room, kitchen, dining room, and parking for 2 cars.",
    height=120
)
c1, c2 = st.columns(2)
with c1:
    generate = st.button("Generate 2D + 3D design", type="primary", use_container_width=True)
with c2:
    st.button("Reset session", use_container_width=True, on_click=lambda: st.session_state.clear())

if generate or "spec_json" not in st.session_state:
    try:
        spec = parse_prompt(prompt, project_type, width, depth, floors, bedrooms, bathrooms, parking)
        spec.units = units
        st.session_state["spec_json"] = spec.model_dump()
    except (ValidationError, ValueError) as exc:
        st.error(f"Could not interpret project: {exc}")

if "spec_json" in st.session_state:
    spec = ProjectSpec(**st.session_state["spec_json"])
    rooms = room_layout(spec)
    checks = validate_plan(spec, rooms)

    st.subheader("Interactive engineering model")
    st.info("The 3D view includes schematic furniture and fixtures (beds, wardrobes, sofas, kitchen counters, bathroom fixtures, dining furniture, cars, and glazed window panels where applicable). It is a furnished concept model, not a detailed BIM model or construction drawing.")
    tab2d, tab3d = st.tabs(["📐 2D drawing", "🏢 3D view"])
    with tab2d:
        st.plotly_chart(make_2d_figure(spec, rooms), use_container_width=True)
    with tab3d:
        st.plotly_chart(make_3d_figure(spec, rooms, floor_height), use_container_width=True)
        st.caption("Use your mouse to rotate, zoom, and pan the 3D model. The open-top dollhouse view shows floors, partition walls, window glazing, and representative furniture/fixtures selected by room type.")

    a, b = st.columns(2)
    with a:
        st.subheader("Project specification")
        st.json(spec.model_dump())
        st.subheader("Generated spaces")
        st.dataframe([{"Space":r["name"],"Width":round(r["w"],2),"Depth":round(r["h"],2),
                       "Area":round(r["w"]*r["h"],2),"Units":spec.units} for r in rooms],
                     use_container_width=True, hide_index=True)
    with b:
        st.subheader("Automated checks")
        for item in checks:
            msg = f'{item["status"]}: {item["check"]} — {item["detail"]}'
            if item["status"] == "PASS": st.success(msg)
            elif item["status"] == "FAIL": st.error(msg)
            else: st.warning(msg)

    st.subheader("Export")
    dxf_bytes = export_dxf(spec, rooms)
    st.download_button("⬇️ Download 2D CAD drawing (.dxf)", dxf_bytes,
                       "preliminary_civil_engineering_plan.dxf", "application/dxf", type="primary")
    report = {"project":spec.model_dump(),"spaces":rooms,"automated_checks":checks,
              "visualization":{"floor_height":floor_height,"total_height":floor_height*spec.floors},
              "limitations":["Schematic layout and furnished conceptual 3D visualization only; furniture dimensions and clearances are illustrative.",
                "No detailed BIM elements, openings, stairs, MEP, structural analysis, or code certification.",
                "Professional review is required before permitting or construction."]}
    st.download_button("Download project report (.json)", json.dumps(report,indent=2),
                       "engineering_project_report.json","application/json")

st.divider()
st.caption("Prototype only. The current prompt parser uses simple pattern matching, not an LLM. 3D blocks illustrate space allocation and floor heights; they do not represent verified walls or structural elements.")
