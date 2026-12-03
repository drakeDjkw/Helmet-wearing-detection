"""Overview page: what the app does, how to read results, where to start."""

import streamlit as st

# Same colours as the boxes drawn by app/helmet_utils.py (converted from BGR).
RED, ORANGE, GREEN, GREY, AMBER = "#E60000", "#FF8C00", "#00C800", "#6E6E6E", "#FFBF00"

# ---------------------------------------------------------------- hero
st.markdown(
    """
    <div class="hw-hero">
      <h1>⛑️ Helmet Wearing Detection</h1>
      <p>Flags construction workers who are not wearing a safety helmet, so a safety
      officer only needs to review the frames that matter.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- start here
st.subheader("Start here")
c1, c2, c3 = st.columns(3)
with c1, st.container(border=True):
    st.markdown("#### :material/photo_camera: Image")
    st.caption("Upload a photo. Closest match to how the model was evaluated.")
    st.page_link("pages/1_Image_Detection.py", label="Open Image Detection",
                 icon=":material/arrow_forward:")
with c2, st.container(border=True):
    st.markdown("#### :material/movie: Video")
    st.caption("Upload a recording. Get an annotated video, alerts with snapshots "
               "and moments to review.")
    st.page_link("pages/2_Video_Detection.py", label="Open Video Detection",
                 icon=":material/arrow_forward:")
with c3, st.container(border=True):
    st.markdown("#### :material/videocam: Realtime")
    st.caption("Use a webcam with live alerts (red border, optional sound) and an alert log.")
    st.page_link("pages/3_Realtime_Detection.py", label="Open Realtime Detection",
                 icon=":material/arrow_forward:")

st.write("")

# ---------------------------------------------------------------- how to read a result
st.subheader("How to read a result")
statuses = [
    (RED, "Violation",
     "A head without a helmet above the alert cutoff. Confirm on the image, then speak "
     "to the worker or crew supervisor."),
    (ORANGE, "Uncertain: check by eye",
     "Lower-confidence head without a helmet, or one head with both labels. No alert; "
     "decide from the image."),
    (GREY, "No people detected",
     "No heads found. Not reported as compliant: workers may be present that the model missed."),
    (GREEN, "Compliant",
     "Every detected head wears a helmet."),
]
cols = st.columns(4)
for col, (colour, title, text) in zip(cols, statuses):
    col.markdown(
        f'<div class="hw-status" style="--hw-c:{colour}"><b>{title}</b>'
        f"<span>{text}</span></div>",
        unsafe_allow_html=True,
    )
st.caption("Files that cannot be read as an image or video are rejected with a reason.")

st.write("")

# ---------------------------------------------------------------- details in tabs
tab_classes, tab_alerts, tab_limits = st.tabs(
    [":material/category: Classes", ":material/notifications: Alerts",
     ":material/warning: Limitations"]
)

with tab_classes:
    st.markdown(
        f"""
        <table class="hw-class">
          <tr><th>Class</th><th>Meaning</th><th>Used for alerts</th></tr>
          <tr><td><span class="hw-dot" style="background:{RED}"></span><code>Head_without_helmet</code></td>
              <td>A head with no helmet</td><td><b>Yes</b>: raises an alert</td></tr>
          <tr><td><span class="hw-dot" style="background:{GREEN}"></span><code>Helmet_with_head</code></td>
              <td>A head wearing a helmet</td><td>Counted as compliant</td></tr>
          <tr><td><span class="hw-dot" style="background:{AMBER}"></span><code>Helmet_only</code></td>
              <td>A helmet not on a head</td><td>No: shown only</td></tr>
        </table>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Box colours on the result images match the dots above. "
               "Orange boxes mark detections to check by eye.")

with tab_alerts:
    a1, a2 = st.columns(2)
    with a1, st.container(border=True):
        st.markdown("**:material/photo_camera: Image**")
        st.write("A photo with a violation raises an alert (red border and message).")
    with a2, st.container(border=True):
        st.markdown("**:material/movie: Video and webcam**")
        st.write("One frame is not enough. An alert is raised when **3 of the last 5** "
                 "processed frames show a violation, stays active while it continues "
                 "(one alert per event) and clears when none of the last 5 does. "
                 "After an alert ends, no new one is raised for **10 s**.")
    st.caption("These values can be changed under *Alert settings* on each page. Each alert "
               "records its start and end, alert latency (first violating frame to alert), "
               "the most heads without a helmet and the highest confidence. The log can be "
               "downloaded as CSV.")

with tab_limits:
    m1, m2, m3 = st.columns(3)
    m1.metric("Missed heads without helmet", "25.8%", "target < 10%", delta_color="off",
              help="57 of 221 on the 300-image test sample")
    m2.metric("Training images", "3,000", help="Sample of WearHelmetDetection.v1i.yolov8")
    m3.metric("Test images", "300", help="Still photographs, not site CCTV footage")
    st.warning(
        "The model can mistake a hood or cap for a helmet and report that worker as "
        "compliant, and it was not tested on site CCTV footage. **Treat every result as a "
        "prompt for human review, not as a final decision.**",
        icon=":material/visibility:",
    )

# ---------------------------------------------------------------- footer
st.divider()
st.markdown(
    '<div class="hw-footer">Baikal School of BRICS, Irkutsk National Research Technical '
    "University · Built with Ultralytics YOLOv8s and Streamlit</div>",
    unsafe_allow_html=True,
)
