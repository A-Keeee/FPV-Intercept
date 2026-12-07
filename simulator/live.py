"""Native live pursuit window; drives the same incremental engine as batch runs."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import font as tkfont, messagebox, scrolledtext, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk
import yaml

from .config import METHODS, effective_plant, get_value, load_config, set_value, validate
from .engine import iter_simulation
from .rendering import camera_image, camera_view_size, font, trajectory_image
from .ros_source import parameter_audit
from .targets import MODES

PHASES = ("等待目标", "正常追击", "短暂续飞", "减速", "旋转搜索", "已进入成功半径", "求解恢复失败")
TARGET_FIELDS = (("target.speed", "目标初速度 m/s"), ("target.accel", "目标加速度 m/s²"),
                 ("target.radius", "圆周/八字半径 m"), ("target.omega", "角频率 rad/s"),
                 ("target.amplitude", "正弦位移幅值 m"), ("target.vertical_amplitude", "八字垂直幅值 m"),
                 ("target.helix_climb_rate", "螺旋垂直速度 m/s"), ("target.zigzag_period", "折线周期 s"),
                 ("target.zigzag_speed", "折线侧向速度 m/s"), ("target.random_interval", "随机更新间隔 s"),
                 ("target.random_accel_std", "随机加速度标准差"), ("target.random_speed_limit", "随机水平速度上限"),
                 ("target.velocity.0", "其他模式基速 N m/s"), ("target.velocity.1", "其他模式基速 E m/s"),
                 ("target.velocity.2", "其他模式基速 D m/s"))
SELF_FIELDS = (("controller.speed_cmd", "自身总速度上限 m/s"), ("controller.d_gain", "速度增量 m/s"),
               ("controller.max_vertical_speed", "垂直速度上限 m/s"),
               ("controller.max_accel_xy", "水平指令变化率 m/s²"), ("controller.max_accel_z", "垂直指令变化率 m/s²"),
               ("plant.max_accel_xy", "实际水平加速度上限 m/s²"), ("plant.max_accel_z", "实际垂直加速度上限 m/s²"),
               ("plant.velocity_tau", "速度响应常数 s"), ("plant.yaw_tau", "偏航响应常数 s"),
               ("initial.self_velocity.0", "自身初速度 N m/s"), ("initial.self_velocity.1", "自身初速度 E m/s"),
               ("initial.self_velocity.2", "自身初速度 D m/s"), ("simulation.duration", "实验时限 s"))
PNG_FIELDS = (("controller.kv", "纵向增益 kv"), ("controller.kz", "水平增益 kz"),
              ("controller.k1_yaw", "偏航比例 k1"), ("controller.k2_yaw", "偏航差分 k2"),
              ("controller.k_ey", "垂直像素补偿"), ("controller.max_vertical_correction", "垂直补偿上限 m/s"),
              ("controller.max_yaw_rate", "偏航率上限 rad/s"), ("controller.max_yaw_accel", "偏航加速度 rad/s²"))
ISB_FIELDS = (("isb_nmpc.intercept_speed", "最大期望接近速度 m/s"),
              ("isb_nmpc.min_intercept_speed", "最小期望接近速度 m/s"),
              ("isb_nmpc.nominal_target_range", "名义距离 m"),
              ("isb_nmpc.max_delta_intercept_speed", "接近速度变化率 m/s²"),
              ("isb_nmpc.Q_velocity", "速度误差权重"), ("isb_nmpc.Q_perception_u", "水平视线权重"),
              ("isb_nmpc.Q_perception_v", "垂直视线权重"), ("isb_nmpc.image_bound_margin", "归一化视场裕量"),
              ("isb_nmpc.max_bodyrate_x", "横滚角速度上限 rad/s"),
              ("isb_nmpc.max_bodyrate_y", "俯仰角速度上限 rad/s"),
              ("isb_nmpc.max_bodyrate_z", "偏航角速度上限 rad/s"),
              ("isb_nmpc.max_roll_angle_deg", "横滚角度上限 °"),
              ("isb_nmpc.min_thrust", "最小推力/质量 m/s²"),
              ("isb_nmpc.max_thrust", "最大推力/质量 m/s²"),
              ("isb_nmpc.control_period", "求解周期 s"))
SCALE_FIELDS = (("scale_aware.tau_slow", "减速 TTC 阈值 s"), ("scale_aware.tau_fast", "高速 TTC 阈值 s"),
                ("scale_aware.alpha_min", "TTC 因子下限"), ("scale_aware.gamma_min", "最小扩张率 1/s"),
                ("scale_aware.uncertainty_sigma", "不确定性倍数"), ("scale_aware.max_visual_weight_gain", "视觉权重增幅上限"),
                ("scale_aware.process_noise", "尺度变化率过程噪声"), ("scale_aware.measurement_std_px", "假设框噪声标准差 px"),
                ("scale_aware.max_age", "尺度观测最大年龄 s"), ("scale_aware.shape_rate_sigma", "宽高一致性尺度 1/s"),
                ("scale_aware.max_bearing_angle_deg", "TTC 最大离轴角 °"), ("scale_aware.gamma_horizon_limit", "指数预测短时阈值"))
SVPN_FIELDS = (
    ("svpn_ttc.nominal_forward_speed_mps", "名义前向速度 m/s"),
    ("svpn_ttc.cruise_acceleration_mps2", "巡航加速度 m/s²"),
    ("svpn_ttc.drag_coefficient_s_inv", "线性阻尼系数 1/s"),
    ("svpn_ttc.max_total_acceleration_mps2", "总加速度上限 m/s²"),
    ("svpn_ttc.max_lateral_acceleration_mps2", "横向加速度上限 m/s²"),
    ("svpn_ttc.navigation_gain_base", "基础导引增益"),
    ("svpn_ttc.navigation_gain_min", "导引增益下限"),
    ("svpn_ttc.navigation_gain_max", "导引增益上限"),
    ("svpn_ttc.ttc_gain_horizon_s", "增益调节 TTC s"),
    ("svpn_ttc.ttc_speed_horizon_s", "巡航调节 TTC s"),
    ("svpn_ttc.min_cruise_factor", "巡航系数下限"),
    ("svpn_ttc.los_filter_tau_s", "视线滤波时间常数 s"),
    ("svpn_ttc.los_max_gap", "视线最大采样间隔 s"),
    ("svpn_ttc.scale_window_s", "尺度拟合窗口 s"),
    ("svpn_ttc.scale_min_samples", "尺度最少样本数"),
    ("svpn_ttc.scale_gamma_min", "尺度最小扩张率 1/s"),
    ("svpn_ttc.scale_confidence_min", "尺度置信度下限"),
    ("svpn_ttc.scale_shape_rate_sigma", "宽高变化率容差 1/s"),
    ("svpn_ttc.scale_log_residual_sigma", "对数尺度残差容差"),
    ("svpn_ttc.scale_max_age", "尺度观测最大年龄 s"),
    ("svpn_ttc.scale_reset_gap", "尺度重置间隔 s"),
    ("svpn_ttc.truncated_confidence_scale", "截断框置信度系数"),
    ("svpn_ttc.ttc_max_s", "光学 TTC 上限 s"),
    ("svpn_ttc.fov_prediction_horizon_s", "视场预测时域 s"),
    ("svpn_ttc.fov_margin_deg", "视场角预留余量 °"),
    ("svpn_ttc.fov_warn_deg", "视场余量预警阈值 °"),
    ("svpn_ttc.fov_hard_deg", "视场余量下阈值 °"),
    ("svpn_ttc.visibility_gain", "可见性补偿增益"),
    ("svpn_ttc.visibility_time_constant_s", "可见性补偿时间常数 s"),
    ("svpn_ttc.fov_throttle_gain", "视场风险调速增益"),
    ("svpn_ttc.attitude_gain", "姿态增益"),
)
SVPN_ACTUATOR_FIELDS = {"isb_nmpc.max_bodyrate_x", "isb_nmpc.max_bodyrate_y", "isb_nmpc.max_bodyrate_z",
                        "isb_nmpc.min_thrust", "isb_nmpc.max_thrust"}
SENSOR_FIELDS = (("scale_sensor.target_width", "仿真目标宽度 m"), ("scale_sensor.target_height", "仿真目标高度 m"),
                 ("scale_sensor.target_depth", "仿真目标纵深 m"), ("scale_sensor.target_yaw", "仿真目标初始偏航 rad"),
                 ("scale_sensor.target_yaw_rate", "仿真目标自转 rad/s"), ("scale_sensor.noise_std_px", "生成框噪声标准差 px"),
                 ("scale_sensor.pixel_quantization", "框像素量化步长 px"), ("scale_sensor.drop_probability", "检测框丢帧概率"))
VECTOR_SPEED_FIELDS = {"target.velocity.0", "target.velocity.1", "target.velocity.2"}
ACTIVE_TARGET_FIELDS = {
    "hover": set(), "constant_velocity": {"target.speed"},
    "constant_acceleration": {"target.speed", "target.accel"},
    "circle": {"target.radius", "target.omega"},
    "helix": {"target.radius", "target.omega", "target.helix_climb_rate"},
    "sinusoidal": {"target.amplitude", "target.omega"} | VECTOR_SPEED_FIELDS,
    "zigzag": {"target.zigzag_period", "target.zigzag_speed"} | VECTOR_SPEED_FIELDS,
    "figure_eight": {"target.radius", "target.omega", "target.vertical_amplitude"},
    "random_walk": {"target.random_interval", "target.random_accel_std", "target.random_speed_limit"} | VECTOR_SPEED_FIELDS,
}


class ParameterPage(ttk.Frame):
    def __init__(self, notebook, background):
        super().__init__(notebook)
        self.canvas = tk.Canvas(self, width=1, height=1, highlightthickness=0, bg=background)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self._update_scrollbar)
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, minsize=self.scrollbar.winfo_reqwidth())
        self.rowconfigure(0, weight=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.content = ttk.Frame(self.canvas, padding=(8, 7))
        self.content_item = self.canvas.create_window(0, 0, window=self.content, anchor="nw")
        self.fields = ttk.Frame(self.content)
        self.fields.pack(fill="x")
        self.groups = []
        self.columns = 0
        self.canvas.bind("<Configure>", self._reflow)
        self.content.bind("<Configure>", self._content_resized)

    def _reflow(self, event):
        self.canvas.itemconfigure(self.content_item, width=event.width)
        self.note.configure(wraplength=max(1, event.width-30))
        field_width = max(group.winfo_reqwidth()+14 for group in self.groups)
        columns = max(1, min(4, (event.width-16)//field_width))
        if columns != self.columns:
            for column in range(4):
                active = column < columns
                self.fields.columnconfigure(column, weight=int(active), uniform="fields" if active else "")
            for index, group in enumerate(self.groups):
                group.grid(row=index//columns, column=index % columns, sticky="ew", padx=7, pady=5)
            self.columns = columns

    def _content_resized(self, event):
        self.canvas.configure(scrollregion=(0, 0, event.width, event.height))
        if self.winfo_ismapped():
            self.update_height()

    def update_height(self):
        height = min(self.content.winfo_reqheight(), self.master.master.winfo_height()//3)
        if height > 0 and height != int(self.master.cget("height")):
            self.master.configure(height=height)

    def _update_scrollbar(self, first, last):
        self.scrollbar.set(first, last)
        if float(first) > 0 or float(last) < 1:
            self.scrollbar.grid(row=0, column=1, sticky="ns")
        else:
            self.scrollbar.grid_remove()

    def reveal(self, event):
        widget = event.widget
        top = widget.winfo_rooty()-self.canvas.winfo_rooty()
        bottom = top+widget.winfo_height()
        height = self.canvas.winfo_height()
        if top < 0 or bottom > height:
            offset = top if top < 0 else bottom-height
            self.canvas.yview_moveto((self.canvas.canvasy(0)+offset)/self.content.winfo_height())


class LiveWindow:
    def __init__(self, config, out, *, autoplay=False, root=None):
        config = deepcopy(config)
        # The live experiment follows the user's fixed transverse geometry even
        # when opening an older vector-based snapshot. CLI run can still replay it.
        if config["target"]["mode"] in ("constant_velocity", "constant_acceleration"):
            config["target"]["translation_frame"] = "initial_los_perpendicular"
        self.root = root or tk.Tk()
        self.root.title("ISB-NMPC / PNG 数值仿真 · 横向运动与可调速度/加速度")
        ui_scale = self.root.winfo_fpixels("1i")/96
        width = min(round(1500*ui_scale), self.root.winfo_screenwidth()-80)
        height = min(round(850*ui_scale), self.root.winfo_screenheight()-100)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(1100, 680)
        self.base = deepcopy(config)
        self.out = Path(out)
        self.running = False
        self.result = None
        self.rows = []
        self.photo_scene = self.photo_camera = None
        self.session = 0
        self.closed = False
        self.saved = False
        self.tick_timer = None
        self.resize_timer = None
        self.idle_render_timer = None
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TLabel", font=("sans-serif", 11))
        style.configure("TButton", padding=(12, 6))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)
        self.header = ttk.Frame(self.root, padding=(18, 12))
        self.header.grid(row=0, column=0, sticky="ew")
        self.header.columnconfigure(1, weight=1)
        self.method_controls = ttk.Frame(self.header)
        self.method_controls.grid(row=0, column=0, sticky="w")
        ttk.Label(self.method_controls, text="视觉控制数值仿真", font=("sans-serif", 20, "bold")).pack(side="left")
        ttk.Label(self.method_controls, text="控制方法").pack(side="left", padx=(20, 6))
        self.method = tk.StringVar(value=config["controller"]["method"])
        ttk.Combobox(self.method_controls, textvariable=self.method, values=METHODS,
                     state="readonly", width=26).pack(side="left")
        self.parity_text = tk.StringVar()
        self.parity_label = ttk.Label(self.header, textvariable=self.parity_text)
        controls = ttk.Frame(self.root, padding=(18, 0, 18, 10))
        controls.grid(row=1, column=0, sticky="ew")
        controls.columnconfigure(1, weight=1)
        selectors, actions, files = (ttk.Frame(controls) for _ in range(3))
        self.control_groups = selectors, actions, files
        ttk.Label(selectors, text="目标运动").pack(side="left", padx=(0, 6))
        self.motion = tk.StringVar(value=config["target"]["mode"])
        ttk.Combobox(selectors, textvariable=self.motion, values=MODES, state="readonly", width=21).pack(side="left")
        ttk.Label(selectors, text="观测").pack(side="left", padx=(15, 6))
        self.observer = tk.StringVar(value=config["observer"]["mode"])
        ttk.Combobox(selectors, textvariable=self.observer, values=("fov", "ideal"), state="readonly", width=6).pack(side="left")
        ttk.Label(selectors, text="播放倍率").pack(side="left", padx=(15, 6))
        self.speed = tk.StringVar(value=str(config["visualization"]["speed"]))
        ttk.Combobox(selectors, textvariable=self.speed, values=("0.25", "0.5", "1.0", "2.0", "4.0"), state="readonly", width=5).pack(side="left")
        self.speed.trace_add("write", lambda *_: self._anchor())
        self.play_button = ttk.Button(actions, text="开始", width=8, command=self.toggle)
        self.play_button.pack(side="left", padx=4)
        ttk.Button(actions, text="重启 / 应用参数", width=0, command=self.restart).pack(side="left", padx=4)
        ttk.Button(actions, text="恢复原 launch 参数", width=0, command=self.restore).pack(side="left", padx=4)
        ttk.Button(files, text="参数核对", width=0, command=self.audit_dialog).pack(side="right", padx=4)
        ttk.Button(files, text="保存当前画面", width=0, command=self.save_images).pack(side="right", padx=4)
        self.views = ttk.Frame(self.root)
        self.views.grid(row=2, column=0, sticky="nsew", padx=18)
        self.views.grid_propagate(False)
        self.views.columnconfigure(0, weight=1)
        self.views.rowconfigure(0, weight=1)
        self.scene = tk.Canvas(self.views, width=1, height=1, bg="#f6f8fa", highlightthickness=1, highlightbackground="#d2dae3")
        self.camera = tk.Canvas(self.views, width=1, height=1, bg="#243642", highlightthickness=1, highlightbackground="#d2dae3")
        self.scene.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        self.camera.grid(row=0, column=1, rowspan=3, sticky="nsew")
        metrics = ttk.Frame(self.views, padding=(0, 6))
        metrics.grid(row=1, column=0, sticky="ew", padx=(0, 16))
        self.metrics_text = tk.StringVar()
        self.progress = ttk.Progressbar(metrics, maximum=config["simulation"]["duration"], length=120)
        self.progress.pack(side="right", padx=(12, 0))
        self.metrics_label = ttk.Label(metrics, textvariable=self.metrics_text, font=("sans-serif", 11))
        self.metrics_label.pack(side="left")
        self.tab_font = tkfont.Font(root=self.root, family="sans-serif", size=11)
        style.configure("Parameters.TNotebook.Tab", font=self.tab_font, padding=(5, 3))
        self.parameters = ttk.Notebook(self.views, style="Parameters.TNotebook")
        self.parameters.grid(row=2, column=0, sticky="ew", padx=(0, 16))
        self.entries = {}
        self.entry_widgets = {}
        self.field_labels = {}
        self.scale_switches = {key: tk.BooleanVar(value=config["scale_aware"][key])
                               for key in ("ttc_enabled","box_fov_enabled","dynamic_cost_enabled")}
        self.sensor_shape = tk.StringVar(value=config["scale_sensor"]["shape"])
        tabs = (("目标运动", TARGET_FIELDS,
                 "匀速/匀加速沿初始连线的固定水平垂线运动；初速度和加速度可带正负号。灰色项不用于当前模式。"),
                ("自身速度与加速度", SELF_FIELDS,
                 "PNG 使用速度内环。ISB-NMPC 中此页的模型响应参数只用于失观恢复环；实际拦截执行推力/角速度。D 向下为正。"),
                ("PNG 与偏航", PNG_FIELDS,
                 "控制公式保持原视觉 PNG；修改参数会在核对结果中标记。修改后点击“重启 / 应用参数”。"),
                ("ISB-NMPC", ISB_FIELDS,
                 "纯视线＋自身状态；求解周期保持 0.05 s，与官方预测步长一致。期望接近速度不是自身总速度硬限。修改后点击“重启 / 应用参数”。"),
                ("Scale-Aware", SCALE_FIELDS,
                 "光学 TTC 不是绝对距离；动态视觉权重有增幅上限。修改后点击“重启 / 应用参数”。"),
                ("SVPN-TTC", SVPN_FIELDS,
                 "名义前向速度应约等于巡航加速度除以线性阻尼系数。推力及机体角速度限制在 ISB-NMPC 页。修改后点击“重启 / 应用参数”。"),
                ("检测框仿真", SENSOR_FIELDS,
                 "物理尺寸仅用于生成观测，不传给控制器。cuboid 为三维目标，billboard 用于针孔尺度解析验证。"))
        for title, fields, note in tabs:
            tab = ParameterPage(self.parameters, style.lookup("TFrame", "background"))
            self.parameters.add(tab, text=title)
            if title == "SVPN-TTC":
                self.svpn_page = tab
            for key, label in fields:
                group = ttk.Frame(tab.fields)
                tab.groups.append(group)
                label_widget = ttk.Label(group, text=label)
                label_widget.pack(side="left")
                self.field_labels[key] = (label_widget, label)
                variable = tk.StringVar(value=str(get_value(config, key)))
                self.entries[key] = variable
                widget = ttk.Entry(group, textvariable=variable, width=9)
                widget.pack(side="left", padx=(8, 0))
                widget.bind("<FocusIn>", tab.reveal)
                self.entry_widgets[key] = widget
            if title == "Scale-Aware":
                switches = ttk.Frame(tab.content)
                switches.pack(anchor="w")
                self.scale_checkbuttons = []
                for key, label in (("ttc_enabled","TTC 调速"),("box_fov_enabled","检测框及终端约束"),("dynamic_cost_enabled","动态居中代价")):
                    button = ttk.Checkbutton(switches,text=label,variable=self.scale_switches[key])
                    button.pack(side="left",padx=10)
                    button.bind("<FocusIn>", tab.reveal)
                    self.scale_checkbuttons.append(button)
            if title == "检测框仿真":
                self.shape_widget = ttk.Combobox(tab.content,textvariable=self.sensor_shape,values=("cuboid","billboard"),state="readonly",width=14)
                self.shape_widget.pack(anchor="w", padx=7)
                self.shape_widget.bind("<FocusIn>", tab.reveal)
            tab.note = ttk.Label(tab.content, text=note)
            tab.note.pack(anchor="w", padx=7, pady=(6, 0))
        self.tab_text_width = sum(self.tab_font.measure(title) for title, _, _ in tabs)
        self.motion.trace_add("write", lambda *_: self._update_target_fields())
        self.method.trace_add("write", lambda *_: self._update_controller_fields())
        self._update_target_fields()
        self._update_controller_fields()
        self.status_text = tk.StringVar(value="fov：准确检测且受相机视场限制；ideal：全向理想观测。场景从起飞后的状态开始。")
        self.status_label = ttk.Label(self.root, textvariable=self.status_text, padding=(18, 10, 18, 10))
        self.status_label.grid(row=3, column=0, sticky="ew")
        self.root.bind("<space>", lambda event: self.toggle()
                       if not isinstance(event.widget, (ttk.Entry, ttk.Checkbutton, ttk.Button)) else None)
        self.root.bind("<Configure>", self._resize_window)
        self.parameters.bind("<<NotebookTabChanged>>", self._resize_parameters)
        self.parameters.bind("<Configure>", self._resize_tab_labels)
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.root.bind(event, self._scroll_parameters, add=True)
        self.views.bind("<Configure>", self._resize_views)
        metrics.bind("<Configure>", self._resize_metrics)
        for canvas in (self.scene, self.camera):
            canvas.bind("<Configure>", self._render_if_ready)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._reset(config)
        self.tick_timer = self.root.after(60, self.tick)
        if autoplay:
            self.toggle()

    def _resize_window(self, event):
        if event.widget is not self.root:
            return
        width = max(1, event.width-36)
        if self.method_controls.winfo_reqwidth()+self.parity_label.winfo_reqwidth()+12 <= width:
            self.parity_label.grid(row=0, column=1, columnspan=1, sticky="e")
        else:
            self.parity_label.grid(row=1, column=0, columnspan=2, sticky="w")
        selectors, actions, files = self.control_groups
        controls_width = sum(group.winfo_reqwidth() for group in self.control_groups)
        if controls_width+12 <= width:
            selectors.grid(row=0, column=0, columnspan=1, sticky="w")
            actions.grid(row=0, column=1, sticky="w", padx=(12, 0))
            files.grid(row=0, column=2, sticky="e")
        else:
            selectors.grid(row=0, column=0, columnspan=3, sticky="w")
            actions.grid(row=1, column=0, sticky="w", padx=0)
            files.grid(row=1 if actions.winfo_reqwidth()+files.winfo_reqwidth() <= width else 2,
                       column=2, sticky="e")
        self.status_label.configure(wraplength=width)

    def _resize_metrics(self, event):
        self.metrics_label.configure(wraplength=max(1, event.width-132))

    def _resize_parameters(self, _=None):
        page = self.parameters.nametowidget(self.parameters.select())
        page.update_height()

    def _resize_tab_labels(self, event):
        available = event.width-14*len(self.parameters.tabs())
        size = max(7, min(11, 11*available//self.tab_text_width))
        if size != self.tab_font.cget("size"):
            self.tab_font.configure(size=size)

    def _scroll_parameters(self, event):
        page = self.parameters.nametowidget(self.parameters.select())
        if not str(event.widget).startswith(f"{page}."):
            return
        direction = -1 if event.num == 4 or event.delta > 0 else 1
        page.canvas.yview_scroll(direction, "units")
        return "break"

    def _anchor(self):
        self.wall_anchor = time.perf_counter()
        self.sim_anchor = float(self.rows[-1][0]) if self.rows else 0.

    def _update_target_fields(self):
        active = ACTIVE_TARGET_FIELDS[self.motion.get()]
        for key, _ in TARGET_FIELDS:
            self.entry_widgets[key].config(state="normal" if key in active else "disabled")

    def _update_controller_fields(self):
        method = self.method.get()
        isb = method in ("isb_nmpc", "scale_aware_isb_nmpc")
        scale = method == "scale_aware_isb_nmpc"
        svpn = method == "svpn_ttc"
        uses_box = scale or svpn
        for key, widget in self.entry_widgets.items():
            if key.startswith("controller."):
                active = method == "png"
            elif key.startswith("isb_nmpc."):
                active = isb or (svpn and key in SVPN_ACTUATOR_FIELDS)
            elif key.startswith("scale_aware."):
                active = scale
            elif key.startswith("scale_sensor."):
                active = uses_box
            elif key.startswith("svpn_ttc."):
                active = svpn
            elif key.startswith("plant."):
                active = not svpn
            else:
                continue
            widget.config(state="normal" if active else "disabled")
        for button in self.scale_checkbuttons:
            button.config(state="normal" if scale else "disabled")
        self.shape_widget.config(state="readonly" if uses_box else "disabled")
        recovery_labels = {"plant.max_accel_xy": "恢复水平加速度 m/s²", "plant.max_accel_z": "恢复垂直加速度 m/s²",
                           "plant.velocity_tau": "恢复速度响应常数 s", "plant.yaw_tau": "恢复姿态响应常数 s"}
        for key, label in recovery_labels.items():
            widget, original = self.field_labels[key]
            widget.config(text=label if isb else original)
        if svpn:
            self.parameters.select(self.svpn_page)

    def _reset(self, config):
        new_engine = iter_simulation(config)
        try:
            columns, row = next(new_engine)
        except Exception:
            new_engine.close()
            raise
        if hasattr(self, "engine"):
            self.engine.close()
        self.config = deepcopy(config)
        self.engine = new_engine
        self.columns = columns
        self.rows = [row]
        self.result = None
        self.saved = False
        self.session += 1
        self.running = False
        self.play_button.config(text="开始")
        self.progress["maximum"] = config["simulation"]["duration"]
        method = config["controller"]["method"]
        guidance = f"导引 {1/config['simulation']['guidance_period']:g}Hz"
        if method == "svpn_ttc":
            self.parity_text.set(f"SVPN-TTC · 四旋翼动力学  ·  {guidance}")
        else:
            if method == "png":
                label = "PNG · 与原 launch 一致" if parameter_audit(config)["identical"] else "PNG · 含参数覆盖"
                period = config["simulation"]["control_period"]
            else:
                label = "Scale-Aware · 视线＋像素框" if method == "scale_aware_isb_nmpc" else "ISB-NMPC · 纯视线 · 四旋翼动力学"
                period = config["isb_nmpc"]["control_period"]
            self.parity_text.set(f"{label}  ·  控制 {1/period:g}Hz / {guidance}")
        self._anchor()
        if self.idle_render_timer is None:
            self.idle_render_timer = self.root.after_idle(self._render_after_reset)

    def _render_after_reset(self):
        self.idle_render_timer = None
        self._resize_views()
        self.render()

    def restart(self):
        try:
            config = deepcopy(self.base)
            method = self.method.get()
            if config["controller"]["method"] != method:
                config["plant"]["model"] = "auto"
            config["controller"]["method"] = method
            config["target"]["mode"] = self.motion.get()
            config["observer"]["mode"] = self.observer.get()
            if config["target"]["mode"] in ("constant_velocity", "constant_acceleration"):
                config["target"]["translation_frame"] = "initial_los_perpendicular"
            for key, variable in self.entries.items():
                if str(self.entry_widgets[key].cget("state")) == "disabled":
                    continue
                parse = int if key == "svpn_ttc.scale_min_samples" else float
                try:
                    value = parse(variable.get())
                except ValueError as error:
                    raise ValueError(f"参数 {key} 格式错误（{error}）") from error
                set_value(config, key, value)
            if method == "scale_aware_isb_nmpc":
                for key, variable in self.scale_switches.items():
                    config["scale_aware"][key] = variable.get()
            if method in ("scale_aware_isb_nmpc", "svpn_ttc"):
                config["scale_sensor"]["shape"] = self.sensor_shape.get()
            validate(config)
            self._reset(config)
        except (ValueError, TypeError, OSError) as error:
            messagebox.showerror("参数错误", str(error), parent=self.root)
            return
        self.status_text.set("实验已重置；点击开始。当前方法与模型已写入结果参数。")

    def restore(self):
        source = self.base["source"]
        config = load_config(overrides=[f"source.repository={source['repository']}",
                                       f"source.params_file={source['params_file']!r}",
                                       f"source.sync_camera_resolution={source['sync_camera_resolution']}"])
        # Only restore ROS/controller settings. Keep target and numerical plant
        # experiment inputs, including pending values in the window.
        config["target"] = deepcopy(self.config["target"])
        config["plant"] = deepcopy(self.config["plant"])
        for key in ("image_width", "image_height"):
            config["observer"][key] = self.config["observer"][key]
        # Preserve the applied pair here; restart() handles a pending selection
        # and chooses auto instead of carrying an incompatible legacy model.
        config["controller"]["method"] = self.config["controller"]["method"]
        config["isb_nmpc"] = deepcopy(self.config["isb_nmpc"])
        config["scale_aware"] = deepcopy(self.config["scale_aware"])
        config["scale_sensor"] = deepcopy(self.config["scale_sensor"])
        config["svpn_ttc"] = deepcopy(self.config["svpn_ttc"])
        config["initial"]["self_position"][:2] = self.config["initial"]["self_position"][:2]
        self.base = config
        for key, variable in self.entries.items():
            if key.startswith("controller."):
                variable.set(str(get_value(config, key)))
        self.observer.set("fov")
        self.restart()
        self.status_text.set("已恢复原 launch 的控制参数；保留窗口中的目标运动和数值模型参数。")

    def toggle(self):
        if self.result is not None:
            self.restart()
        self.running = not self.running
        self.play_button.config(text="暂停" if self.running else "继续")
        self._anchor()

    def advance_to(self, sim_time, budget=float("inf")):
        """Advance real integration steps, also usable by headless GUI QA."""
        started = time.perf_counter()
        while self.result is None and self.rows[-1][0] < sim_time:
            if time.perf_counter()-started > budget:
                break
            try:
                self.columns, row = next(self.engine)
                self.rows.append(row)
            except StopIteration as done:
                self.result = done.value
                self.running = False
                self.play_button.config(text="重新开始")
                self.save_result()

    def tick(self):
        self.tick_timer = None
        if self.closed:
            return
        if self.running:
            desired = self.sim_anchor+(time.perf_counter()-self.wall_anchor)*float(self.speed.get())
            self.advance_to(desired, budget=.025)
            self.render()
        self.tick_timer = self.root.after(max(10, round(1000/self.config["visualization"]["fps"])), self.tick)

    def _resize_views(self, _=None):
        width, _ = camera_view_size(self.config["observer"], (
            max(1, (self.views.winfo_width()-16)//2), max(1, self.views.winfo_height()-2)))
        if width != int(self.camera.cget("width")):
            self.camera.configure(width=width)
        self._resize_parameters()

    def _render_if_ready(self, _=None):
        if not self.closed and self.rows and not self.running:
            if self.resize_timer is not None:
                self.root.after_cancel(self.resize_timer)
            self.resize_timer = self.root.after(100, self._render_after_resize)

    def _render_after_resize(self):
        self.resize_timer = None
        self.render()

    def images(self, size=(960, 540), *, camera_size=None):
        data = np.asarray(self.rows)
        row = dict(zip(self.columns, self.rows[-1]))
        own = np.column_stack([data[:, self.columns.index("self_"+a)] for a in "xyz"])
        target = np.column_stack([data[:, self.columns.index("target_"+a)] for a in "xyz"])
        attitude = tuple(row[a] for a in ("roll", "pitch", "yaw"))
        scene = trajectory_image(own, target, attitude, self.config, row["time_s"], size)
        if camera_size is None:
            camera_size = camera_view_size(self.config["observer"], size)
        if self.config["controller"]["method"] == "scale_aware_isb_nmpc":
            index = max(0, int(np.searchsorted(data[:,0],row["bbox_timestamp_s"],side="right")-1))
            frame_attitude = tuple(data[index,self.columns.index(k)] for k in ("roll","pitch","yaw"))
            box = tuple(row[k] for k in ("bbox_u_px","bbox_v_px","bbox_width_px","bbox_height_px","bbox_valid","bbox_truncated"))
            camera = camera_image(own[index],target[index],frame_attitude,self.config,data[index,0],camera_size,box)
        else:
            camera = camera_image(own[-1],target[-1],attitude,self.config,row["time_s"],camera_size)
        return scene, camera

    def render(self):
        if self.closed:
            return
        row = dict(zip(self.columns, self.rows[-1]))
        speed = np.linalg.norm([row["v"+a] for a in "xyz"])
        target_speed = np.linalg.norm([row["target_v"+a] for a in "xyz"])
        phase_label = PHASES[int(row["phase"])]
        if self.config["controller"]["method"] != "png" and int(row["phase"]) == 1:
            phase_label = "视觉跟踪中"
        self.metrics_text.set(f"时间 {row['time_s']:6.2f} s   距离 {row['distance_m']:6.3f} m   自身 {speed:.2f} m/s   目标 {target_speed:.2f} m/s"
                              f"     {phase_label}     丢失消息 {int(row['lost_frames'])}")
        self.progress["value"] = row["time_s"]
        scene_size = (self.scene.winfo_width()-2, self.scene.winfo_height()-2)
        camera_bounds = (self.camera.winfo_width()-2, self.camera.winfo_height()-2)
        if min(*scene_size, *camera_bounds) < 1:
            return
        camera_size = camera_view_size(self.config["observer"], camera_bounds)
        scene, camera = self.images(scene_size, camera_size=camera_size)
        self.photo_scene = ImageTk.PhotoImage(scene, master=self.root)
        self.photo_camera = ImageTk.PhotoImage(camera, master=self.root)
        for canvas, photo in ((self.scene, self.photo_scene), (self.camera, self.photo_camera)):
            canvas.delete("all")
            canvas.create_image(canvas.winfo_width()/2, canvas.winfo_height()/2, image=photo)

    @property
    def session_path(self):
        return self.out / f"session_{self.session:03d}_{self.config['target']['mode']}"

    def save_images(self):
        path = self.session_path
        path.mkdir(parents=True, exist_ok=True)
        observer = self.config["observer"]
        camera_size = int(observer["image_width"]), int(observer["image_height"])
        scene, camera = self.images(camera_size=camera_size)
        scene.save(path/"trajectory_view.png")
        camera.save(path/"camera_view.png")
        preview_size = camera_view_size(observer, scene.size)
        preview = camera.resize(preview_size, Image.Resampling.LANCZOS)
        composite = Image.new("RGB", (scene.width+preview.width, scene.height+60), "#f6f8fa")
        draw = ImageDraw.Draw(composite)
        label = {"png": "视觉 PNG", "isb_nmpc": "ISB-NMPC", "scale_aware_isb_nmpc": "Scale-Aware ISB-NMPC",
                 "svpn_ttc": "SVPN-TTC"}[self.config["controller"]["method"]]
        draw.text((20, 10), f"{label} · {self.config['target']['mode']} · t={self.rows[-1][0]:.2f}s", fill="#243642", font=font(22))
        composite.paste(scene, (0, 60))
        composite.paste(preview, (scene.width, 60+(scene.height-preview.height)//2))
        composite.save(path/"window_preview.png")
        self.status_text.set(f"画面已保存：{path}")
        return path

    def save_result(self):
        self.result.save(self.session_path)
        from .plotting import plot_result
        plot_result(self.result, self.session_path)
        self.save_images()
        summary = self.result.summary
        event = summary.get("failure_reason") or (f"成功时间 {summary['hit_time_s']:.3f}s" if summary["hit"] else "时限内未成功")
        self.status_text.set(f"{event}；数据、参数核对和图像已保存到 {self.session_path}")
        self.saved = True

    def audit_dialog(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("原 launch 参数核对")
        dialog.geometry("850x700")
        text = scrolledtext.ScrolledText(dialog, font=("monospace", 11), wrap="word")
        text.pack(fill="both", expand=True)
        audit = parameter_audit(self.config)
        lines = ["参数来源："+audit.get("params_file", "无"), "",
                 "控制方法："+self.config["controller"]["method"],
                 "飞机模型："+effective_plant(self.config),
                 "结论："+("控制参数及周期完全一致" if audit["identical"] else "控制方法或参数与原 PNG 不同，已逐项标记"), ""]
        for key, value in audit.get("values", {}).items():
            lines.append(f"{'一致' if value['equal'] else '已修改'}  {key}:  原={value['launch']}  当前={value['simulation']}")
        lines.extend(["", "N_png 与原代码一样被保留，但未参与导引公式。",
                      "record_csv / csv_path 是原节点的记录设置；本窗口结果另存本项目 outputs。",
                      "PNG 使用原速度模型；ISB-NMPC 使用官方推力/角速度模型及理想角速度内环。",
                      "两种方法的飞机模型不同。场景从起飞后开始，不代表 PX4 实机或 Gazebo 等价模型。"])
        text.insert("1.0", "\n".join(lines))
        text.config(state="disabled")

    def close(self):
        if self.closed:
            return
        if not self.saved and self.rows:
            path = self.save_images()
            with open(path/"trace_partial.csv", "w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(self.columns)
                writer.writerows(("" if not np.isfinite(x) else x for x in row) for row in self.rows)
            snapshot = deepcopy(self.config)
            snapshot["source"]["sync"] = False
            (path/"config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
            (path/"parameter_audit.json").write_text(json.dumps(parameter_audit(self.config), ensure_ascii=False, indent=2), encoding="utf-8")
        self.closed = True
        for timer in (self.tick_timer, self.resize_timer, self.idle_render_timer):
            if timer is not None:
                self.root.after_cancel(timer)
        self.engine.close()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def open_live(config, out, autoplay=False):
    LiveWindow(config, out, autoplay=autoplay).run()
