from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import tkinter as tk


# -----------------------------
# NES-like constants (integer-only)
# -----------------------------

BOARD_W = 10
VISIBLE_H = 20
HIDDEN_H = 2
BOARD_H = VISIBLE_H + HIDDEN_H

# Input bitfield (per-frame)
IN_LEFT = 0x01
IN_RIGHT = 0x02
IN_DOWN = 0x04
IN_ROTATE = 0x08  # clockwise only

# NES-like DAS timing
DAS_INITIAL_DELAY = 16
DAS_REPEAT_RATE = 6

# Approximate NES line-clear freeze budget (frame-accurate state machine behavior)
LINE_CLEAR_DELAY_FRAMES = 20

PIECE_NAMES = ("I", "O", "T", "S", "Z", "J", "L")


# 4x4-local block coordinates for each rotation state (precomputed; no runtime matrix math)
ROTATIONS: Dict[int, Tuple[Tuple[Tuple[int, int], ...], ...]] = {
	0: (  # I
		((0, 1), (1, 1), (2, 1), (3, 1)),
		((2, 0), (2, 1), (2, 2), (2, 3)),
		((0, 2), (1, 2), (2, 2), (3, 2)),
		((1, 0), (1, 1), (1, 2), (1, 3)),
	),
	1: (  # O
		((1, 0), (2, 0), (1, 1), (2, 1)),
		((1, 0), (2, 0), (1, 1), (2, 1)),
		((1, 0), (2, 0), (1, 1), (2, 1)),
		((1, 0), (2, 0), (1, 1), (2, 1)),
	),
	2: (  # T
		((1, 0), (0, 1), (1, 1), (2, 1)),
		((1, 0), (1, 1), (2, 1), (1, 2)),
		((0, 1), (1, 1), (2, 1), (1, 2)),
		((1, 0), (0, 1), (1, 1), (1, 2)),
	),
	3: (  # S
		((1, 0), (2, 0), (0, 1), (1, 1)),
		((1, 0), (1, 1), (2, 1), (2, 2)),
		((1, 1), (2, 1), (0, 2), (1, 2)),
		((0, 0), (0, 1), (1, 1), (1, 2)),
	),
	4: (  # Z
		((0, 0), (1, 0), (1, 1), (2, 1)),
		((2, 0), (1, 1), (2, 1), (1, 2)),
		((0, 1), (1, 1), (1, 2), (2, 2)),
		((1, 0), (0, 1), (1, 1), (0, 2)),
	),
	5: (  # J
		((0, 0), (0, 1), (1, 1), (2, 1)),
		((1, 0), (2, 0), (1, 1), (1, 2)),
		((0, 1), (1, 1), (2, 1), (2, 2)),
		((1, 0), (1, 1), (0, 2), (1, 2)),
	),
	6: (  # L
		((2, 0), (0, 1), (1, 1), (2, 1)),
		((1, 0), (1, 1), (1, 2), (2, 2)),
		((0, 1), (1, 1), (2, 1), (0, 2)),
		((0, 0), (1, 0), (1, 1), (1, 2)),
	),
}


def gravity_frames_for_level(level: int) -> int:
	if level <= 0:
		return 48
	if level == 1:
		return 43
	if level == 2:
		return 38
	if level == 3:
		return 33
	if level == 4:
		return 28
	if level == 5:
		return 23
	if level == 6:
		return 18
	if level == 7:
		return 13
	if level == 8:
		return 8
	if level == 9:
		return 6
	if 10 <= level <= 12:
		return 5
	if 13 <= level <= 15:
		return 4
	if 16 <= level <= 18:
		return 3
	if 19 <= level <= 28:
		return 2
	return 1  # 29+


def score_base_for_lines(lines: int) -> int:
	if lines == 1:
		return 40
	if lines == 2:
		return 100
	if lines == 3:
		return 300
	if lines == 4:
		return 1200
	return 0


def to_int16(value: int) -> int:
	value &= 0xFFFF
	if value & 0x8000:
		return value - 0x10000
	return value


def initial_transition_lines(start_level: int) -> int:
	"""NES high-start quirk rule.

	For start 0..9 this is (start+1)*10.
	For 10+ it follows the well-known NES min/max threshold behavior.
	"""
	a = (start_level * 10) + 10
	b = max(100, (start_level * 10) - 50)
	return min(a, b)


@dataclass
class NESMemory:
	"""Memory-like layout mirroring classic 6502 style state buckets."""

	# Playfield RAM-like region (0 = empty, otherwise 1..7 piece IDs)
	playfield: List[int] = field(default_factory=lambda: [0] * (BOARD_W * BOARD_H))

	# Active / next piece state
	cur_piece: int = 0
	cur_rot: int = 0
	cur_x: int = 3
	cur_y: int = 0
	next_piece: int = 0
	prev_piece: int = 0

	# RNG state (8-bit LFSR)
	lfsr: int = 0xA5

	# Counters
	frame_counter: int = 0
	gravity_counter: int = 0
	clear_delay_counter: int = 0
	total_lines: int = 0

	# Score: raw signed-16 wrap + display cap path
	score_raw16: int = 0
	score_display: int = 0

	# Level progression
	start_level: int = 0
	level: int = 0
	first_level_threshold: int = 10

	# Lock/grace state
	grounded: int = 0
	lock_grace_frames: int = 0

	# DAS state
	das_dir: int = 0   # -1 left, +1 right, 0 none
	das_charge: int = 0

	# Input edge memory
	prev_input: int = 0

	# Terminal state
	game_over: int = 0


class NESTetrisEngine:
	"""Frame-driven, deterministic NES-style Tetris simulation core."""

	def __init__(self, start_level: int = 0, seed: int = 0xA5):
		if start_level < 0:
			start_level = 0
		self.mem = NESMemory()
		self.mem.start_level = start_level
		self.mem.level = start_level
		self.mem.first_level_threshold = initial_transition_lines(start_level)
		self.mem.lfsr = seed & 0xFF
		if self.mem.lfsr == 0:
			self.mem.lfsr = 1
		self.mem.prev_piece = self._next_piece_index()
		self.mem.next_piece = self._next_piece_index()
		self._spawn_from_next()

	def _idx(self, x: int, y: int) -> int:
		return (y * BOARD_W) + x

	def _blocks(self, piece: int, rot: int) -> Tuple[Tuple[int, int], ...]:
		return ROTATIONS[piece][rot & 3]

	def _collides(self, x: int, y: int, piece: int, rot: int) -> bool:
		for bx, by in self._blocks(piece, rot):
			tx = x + bx
			ty = y + by
			if tx < 0 or tx >= BOARD_W:
				return True
			if ty >= BOARD_H:
				return True
			# Rotation clipping quirk: above-top region is non-colliding.
			if ty >= 0 and self.mem.playfield[self._idx(tx, ty)] != 0:
				return True
		return False

	def _lfsr_step(self) -> int:
		s = self.mem.lfsr & 0xFF
		# x^8 + x^6 + x^5 + x^4 + 1 taps
		fb = ((s >> 7) ^ (s >> 5) ^ (s >> 4) ^ (s >> 3)) & 1
		s = ((s << 1) & 0xFF) | fb
		if s == 0:
			s = 1
		self.mem.lfsr = s
		return s

	def _next_piece_index(self) -> int:
		candidate = self._lfsr_step() % 7
		if candidate == self.mem.prev_piece:
			candidate = self._lfsr_step() % 7
		self.mem.prev_piece = candidate
		return candidate

	def _spawn_from_next(self) -> None:
		self.mem.cur_piece = self.mem.next_piece
		self.mem.next_piece = self._next_piece_index()
		self.mem.cur_rot = 0
		self.mem.cur_x = 3
		self.mem.cur_y = 0
		self.mem.grounded = 0
		self.mem.lock_grace_frames = 0
		if self._collides(self.mem.cur_x, self.mem.cur_y, self.mem.cur_piece, self.mem.cur_rot):
			self.mem.game_over = 1

	def _try_move(self, dx: int, dy: int) -> bool:
		nx = self.mem.cur_x + dx
		ny = self.mem.cur_y + dy
		if self._collides(nx, ny, self.mem.cur_piece, self.mem.cur_rot):
			return False
		self.mem.cur_x = nx
		self.mem.cur_y = ny
		return True

	def _try_rotate_cw(self) -> bool:
		nr = (self.mem.cur_rot + 1) & 3
		if self._collides(self.mem.cur_x, self.mem.cur_y, self.mem.cur_piece, nr):
			return False
		self.mem.cur_rot = nr
		return True

	def _lock_piece(self) -> None:
		for bx, by in self._blocks(self.mem.cur_piece, self.mem.cur_rot):
			tx = self.mem.cur_x + bx
			ty = self.mem.cur_y + by
			if 0 <= tx < BOARD_W and 0 <= ty < BOARD_H:
				self.mem.playfield[self._idx(tx, ty)] = self.mem.cur_piece + 1

		full_rows: List[int] = []
		for y in range(BOARD_H):
			full = 1
			for x in range(BOARD_W):
				if self.mem.playfield[self._idx(x, y)] == 0:
					full = 0
					break
			if full:
				full_rows.append(y)

		cleared = len(full_rows)
		if cleared > 0:
			self._add_line_clear_score(cleared)
			self.mem.total_lines += cleared
			self._update_level_from_lines()
			self.mem.clear_delay_counter = LINE_CLEAR_DELAY_FRAMES
			self._apply_line_clear(full_rows)

		self._spawn_from_next()

	def _apply_line_clear(self, rows: List[int]) -> None:
		rows_set = set(rows)
		dst = BOARD_H - 1
		for src in range(BOARD_H - 1, -1, -1):
			if src in rows_set:
				continue
			if dst != src:
				for x in range(BOARD_W):
					self.mem.playfield[self._idx(x, dst)] = self.mem.playfield[self._idx(x, src)]
			dst -= 1
		while dst >= 0:
			for x in range(BOARD_W):
				self.mem.playfield[self._idx(x, dst)] = 0
			dst -= 1

	def _add_points(self, points: int) -> None:
		self.mem.score_raw16 = to_int16(self.mem.score_raw16 + points)
		self.mem.score_display += points
		if self.mem.score_display > 999_999:
			self.mem.score_display = 999_999

	def _add_line_clear_score(self, lines: int) -> None:
		points = score_base_for_lines(lines) * (self.mem.level + 1)
		self._add_points(points)

	def _update_level_from_lines(self) -> None:
		if self.mem.total_lines < self.mem.first_level_threshold:
			self.mem.level = self.mem.start_level
			return
		bonus = (self.mem.total_lines - self.mem.first_level_threshold) // 10
		self.mem.level = self.mem.start_level + 1 + bonus

	def _active_horizontal_dir(self, input_bits: int) -> int:
		left = 1 if (input_bits & IN_LEFT) else 0
		right = 1 if (input_bits & IN_RIGHT) else 0
		if left and not right:
			return -1
		if right and not left:
			return 1
		return 0

	def _apply_das(self, input_bits: int) -> None:
		d = self._active_horizontal_dir(input_bits)
		if d == 0:
			self.mem.das_dir = 0
			self.mem.das_charge = 0
			return

		if d != self.mem.das_dir:
			self.mem.das_dir = d
			self.mem.das_charge = 0
			self._try_move(d, 0)
			return

		self.mem.das_charge += 1
		c = self.mem.das_charge
		if c >= DAS_INITIAL_DELAY and ((c - DAS_INITIAL_DELAY) % DAS_REPEAT_RATE == 0):
			self._try_move(d, 0)

	def _gravity_step(self) -> None:
		self.mem.gravity_counter += 1
		need = gravity_frames_for_level(self.mem.level)
		if self.mem.gravity_counter < need:
			return
		self.mem.gravity_counter = 0
		self._attempt_down(is_soft_drop=False)

	def _attempt_down(self, is_soft_drop: bool) -> None:
		if self._try_move(0, 1):
			if is_soft_drop:
				self._add_points(1)
			self.mem.grounded = 0
			self.mem.lock_grace_frames = 0
			return

		# Contact: one-frame grace behavior
		if self.mem.grounded == 0:
			self.mem.grounded = 1
			self.mem.lock_grace_frames = 1
			return

		if self.mem.lock_grace_frames > 0:
			self.mem.lock_grace_frames -= 1
			return

		self._lock_piece()

	def step_frame(self, input_bits: int) -> None:
		"""Advance exactly 1 NTSC frame (60.0988Hz simulation tick)."""
		if self.mem.game_over:
			return

		self.mem.frame_counter += 1

		if self.mem.clear_delay_counter > 0:
			self.mem.clear_delay_counter -= 1
			self.mem.prev_input = input_bits
			return

		# Rotate is edge-triggered (clockwise only)
		rotate_pressed = (input_bits & IN_ROTATE) and not (self.mem.prev_input & IN_ROTATE)
		if rotate_pressed:
			self._try_rotate_cw()

		# Horizontal DAS
		self._apply_das(input_bits)

		# Soft drop input (extra downward attempt, gravity unchanged)
		if input_bits & IN_DOWN:
			self._attempt_down(is_soft_drop=True)

		# Natural gravity
		if not self.mem.game_over and self.mem.clear_delay_counter == 0:
			self._gravity_step()

		self.mem.prev_input = input_bits

	def state_digest(self) -> int:
		"""Small deterministic signature for frame-accurate verification."""
		h = 0x1234
		m = self.mem
		values = [
			m.cur_piece, m.cur_rot, m.cur_x, m.cur_y, m.next_piece, m.prev_piece,
			m.lfsr, m.frame_counter & 0xFFFF, m.gravity_counter, m.clear_delay_counter,
			m.total_lines, m.score_raw16 & 0xFFFF, m.score_display & 0xFFFF,
			m.level, m.grounded, m.lock_grace_frames, m.das_dir & 0xFF, m.das_charge,
			m.game_over,
		]
		for v in values:
			h = ((h * 1103) + (v & 0xFFFF)) & 0xFFFFFFFF
		for c in m.playfield:
			h = ((h * 257) ^ c) & 0xFFFFFFFF
		return h

	def render_grid(self) -> List[List[int]]:
		"""Returns visible 20x10 grid with active piece overlaid."""
		grid: List[List[int]] = []
		for y in range(HIDDEN_H, BOARD_H):
			row = []
			for x in range(BOARD_W):
				row.append(self.mem.playfield[self._idx(x, y)])
			grid.append(row)

		if not self.mem.game_over:
			for bx, by in self._blocks(self.mem.cur_piece, self.mem.cur_rot):
				tx = self.mem.cur_x + bx
				ty = self.mem.cur_y + by
				if 0 <= tx < BOARD_W and HIDDEN_H <= ty < BOARD_H:
					grid[ty - HIDDEN_H][tx] = self.mem.cur_piece + 1
		return grid


PSEUDOCODE_6502_STYLE = """
; Frame tick (60.0988 Hz)
FRAME_TICK:
  INC FRAME_COUNTER
  LDA CLEAR_DELAY
  BEQ HANDLE_ACTIVE
  DEC CLEAR_DELAY
  RTS

HANDLE_ACTIVE:
  JSR HANDLE_ROTATE_EDGE
  JSR HANDLE_DAS
  JSR HANDLE_SOFT_DROP
  JSR HANDLE_GRAVITY
  RTS

HANDLE_GRAVITY:
  INC GRAV_COUNTER
  LDA LEVEL
  JSR LOOKUP_GRAVITY_FRAMES ; A = frames/drop
  CMP GRAV_COUNTER
  BNE DONE_GRAV
  LDA #$00
  STA GRAV_COUNTER
  JSR TRY_MOVE_DOWN
DONE_GRAV:
  RTS

TRY_MOVE_DOWN:
  JSR COLLIDES_IF_Y_PLUS_1
  BEQ MOVE_OK
  LDA GROUNDED
  BEQ SET_GRACE
  LDA LOCK_GRACE
  BEQ LOCK_NOW
  DEC LOCK_GRACE
  RTS
SET_GRACE:
  LDA #$01
  STA GROUNDED
  STA LOCK_GRACE
  RTS
MOVE_OK:
  INC CUR_Y
  LDA #$00
  STA GROUNDED
  STA LOCK_GRACE
  RTS

LOCK_NOW:
  JSR WRITE_TETROMINO_TO_PLAYFIELD
  JSR CLEAR_FULL_ROWS
  JSR SPAWN_NEXT
  RTS
"""


def deterministic_proof() -> Tuple[int, int]:
	"""Returns identical digests for two independent runs if simulation is deterministic."""
	script = [
		0,
		IN_RIGHT,
		IN_RIGHT,
		IN_RIGHT,
		IN_DOWN,
		IN_DOWN,
		IN_ROTATE,
		0,
		IN_LEFT,
		IN_DOWN,
	]

	def run_once() -> int:
		e = NESTetrisEngine(start_level=9, seed=0x5D)
		for i in range(240):
			e.step_frame(script[i % len(script)])
		return e.state_digest()

	return run_once(), run_once()


PIECE_COLORS = {
	0: "#0F0F0F",  # empty
	1: "#32E7FF",  # I
	2: "#FFE03A",  # O
	3: "#B04BFF",  # T
	4: "#4DFF66",  # S
	5: "#FF5050",  # Z
	6: "#3E7BFF",  # J
	7: "#FF9A34",  # L
}


class XINPUT_GAMEPAD(ctypes.Structure):
	_fields_ = [
		("wButtons", ctypes.c_ushort),
		("bLeftTrigger", ctypes.c_ubyte),
		("bRightTrigger", ctypes.c_ubyte),
		("sThumbLX", ctypes.c_short),
		("sThumbLY", ctypes.c_short),
		("sThumbRX", ctypes.c_short),
		("sThumbRY", ctypes.c_short),
	]


class XINPUT_STATE(ctypes.Structure):
	_fields_ = [
		("dwPacketNumber", ctypes.c_uint32),
		("Gamepad", XINPUT_GAMEPAD),
	]


class XboxController:
	# Button masks
	DPAD_UP = 0x0001
	DPAD_DOWN = 0x0002
	DPAD_LEFT = 0x0004
	DPAD_RIGHT = 0x0008
	START = 0x0010
	BACK = 0x0020
	LEFT_SHOULDER = 0x0100
	RIGHT_SHOULDER = 0x0200
	A = 0x1000
	B = 0x2000
	X = 0x4000
	Y = 0x8000

	DEADZONE_L = 7849

	def __init__(self, index: int = 0):
		self.index = index
		self._xinput = None
		self.connected = False
		self._bind_xinput()

	def _bind_xinput(self) -> None:
		for dll_name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
			try:
				dll = ctypes.WinDLL(dll_name)
				func = dll.XInputGetState
				func.argtypes = [ctypes.c_uint32, ctypes.POINTER(XINPUT_STATE)]
				func.restype = ctypes.c_uint32
				self._xinput = func
				break
			except Exception:
				continue

	def poll(self) -> Dict[str, bool]:
		state = {
			"left": False,
			"right": False,
			"down": False,
			"rotate": False,
			"restart": False,
			"quit": False,
		}
		if self._xinput is None:
			self.connected = False
			return state

		xs = XINPUT_STATE()
		result = self._xinput(self.index, ctypes.byref(xs))
		if result != 0:
			self.connected = False
			return state

		self.connected = True
		btn = xs.Gamepad.wButtons
		lx = int(xs.Gamepad.sThumbLX)
		ly = int(xs.Gamepad.sThumbLY)

		state["left"] = bool(btn & self.DPAD_LEFT) or (lx < -self.DEADZONE_L)
		state["right"] = bool(btn & self.DPAD_RIGHT) or (lx > self.DEADZONE_L)
		state["down"] = bool(btn & self.DPAD_DOWN) or (ly < -self.DEADZONE_L)
		state["rotate"] = bool(btn & (self.A | self.X | self.RIGHT_SHOULDER))
		state["restart"] = bool(btn & self.Y)
		state["quit"] = bool(btn & self.BACK)
		return state


class TetrisApp:
	def __init__(self, start_level: int = 0, seed: int = 0xA5):
		self.root = tk.Tk()
		self.root.title("NES Tetris Logic Playground")
		self.root.resizable(True, True)

		sw = self.root.winfo_screenwidth()
		sh = self.root.winfo_screenheight()
		if sw >= 1920 and sh >= 1080:
			self.root.geometry("1800x1000")
		else:
			self.root.geometry("1366x768")
		self.root.minsize(960, 540)

		self.control_bar = tk.Frame(self.root, bg="#101010")
		self.control_bar.pack(fill="x")
		self.hz_var = tk.IntVar(value=60)
		tk.Label(self.control_bar, text="Refresh Hz:", bg="#101010", fg="#f2f2f2", font=("Consolas", 11, "bold")).pack(side="left", padx=(10, 6), pady=6)
		for hz in (50, 60, 120):
			tk.Radiobutton(
				self.control_bar,
				text=str(hz),
				value=hz,
				variable=self.hz_var,
				command=self._hz_changed,
				indicatoron=False,
				width=5,
				bg="#1e1e1e",
				fg="#f2f2f2",
				selectcolor="#355a9a",
				activebackground="#2e2e2e",
				activeforeground="#ffffff",
				font=("Consolas", 10, "bold"),
			).pack(side="left", padx=3, pady=6)
		self.start_btn = tk.Button(
			self.control_bar,
			text="Start",
			command=self._start_clicked,
			bg="#2f6feb",
			fg="#ffffff",
			activebackground="#3f7ffb",
			activeforeground="#ffffff",
			font=("Consolas", 11, "bold"),
			padx=14,
		)
		self.start_btn.pack(side="right", padx=10, pady=6)

		self.canvas = tk.Canvas(self.root, bg="#121212", highlightthickness=0)
		self.canvas.pack(fill="both", expand=True)

		self.status_var = tk.StringVar(value="")
		self.status = tk.Label(self.root, textvariable=self.status_var, anchor="w", bg="#1b1b1b", fg="#eaeaea")
		self.status.pack(fill="x")

		self.engine: NESTetrisEngine | None = None
		self.mode = "menu"  # menu | playing | gameover
		self.start_level = start_level
		self.seed = seed & 0xFF
		self.tick_hz = int(self.hz_var.get())
		self.frame_ms = max(1, round(1000 / self.tick_hz))
		self.controller = XboxController()
		self._prev_pad_restart = False
		self._prev_pad_quit = False

		self.key_held = {
			"Left": False,
			"Right": False,
			"Down": False,
			"Rotate": False,
		}

		self.root.bind("<KeyPress>", self._on_key_press)
		self.root.bind("<KeyRelease>", self._on_key_release)
		self.root.bind("<Configure>", self._on_resize)

		# Dynamic layout values
		self.pad = 16
		self.cell = 32
		self.board_px_w = BOARD_W * self.cell
		self.board_px_h = VISIBLE_H * self.cell
		self.board_x = self.pad
		self.board_y = self.pad
		self.side_x = self.board_x + self.board_px_w + self.pad
		self.side_w = 220
		self._recompute_layout(1800, 1000)

		self.running = True
		self._tick()

	def _hz_changed(self) -> None:
		self.tick_hz = int(self.hz_var.get())
		self.frame_ms = max(1, round(1000 / self.tick_hz))

	def _start_clicked(self) -> None:
		self.tick_hz = int(self.hz_var.get())
		self.frame_ms = max(1, round(1000 / self.tick_hz))
		self.engine = NESTetrisEngine(start_level=self.start_level, seed=self.seed)
		self.mode = "playing"
		if self.control_bar.winfo_manager():
			self.control_bar.pack_forget()
		self._prev_pad_restart = False
		self._prev_pad_quit = False
		self.root.focus_set()

	def _open_menu(self, game_over: bool) -> None:
		self.mode = "gameover" if game_over else "menu"
		self.start_btn.configure(text="Start Again" if game_over else "Start")
		if not self.control_bar.winfo_manager():
			self.control_bar.pack(fill="x", before=self.canvas)

	def _on_resize(self, event: tk.Event) -> None:
		if event.widget is self.root:
			self._recompute_layout(max(event.width, 960), max(event.height, 540))

	def _recompute_layout(self, width: int, height: int) -> None:
		self.pad = max(8, min(width, height) // 60)
		self.side_w = max(170, width // 8)
		available_w = width - (self.pad * 3) - self.side_w
		available_h = height - (self.pad * 2)
		cell_w = max(12, available_w // BOARD_W)
		cell_h = max(12, available_h // VISIBLE_H)
		self.cell = max(12, min(cell_w, cell_h))
		self.board_px_w = BOARD_W * self.cell
		self.board_px_h = VISIBLE_H * self.cell
		total_w = self.board_px_w + self.pad + self.side_w
		self.board_x = max(self.pad, (width - total_w) // 2)
		self.board_y = self.pad
		self.side_x = self.board_x + self.board_px_w + self.pad

	def _on_key_press(self, event: tk.Event) -> None:
		k = event.keysym
		if k in ("Left", "a", "A"):
			self.key_held["Left"] = True
		elif k in ("Right", "d", "D"):
			self.key_held["Right"] = True
		elif k in ("Down", "s", "S"):
			self.key_held["Down"] = True
		elif k in ("Up", "x", "X", "space"):
			self.key_held["Rotate"] = True
		elif k in ("Escape",):
			self.running = False
			self.root.destroy()

	def _on_key_release(self, event: tk.Event) -> None:
		k = event.keysym
		if k in ("Left", "a", "A"):
			self.key_held["Left"] = False
		elif k in ("Right", "d", "D"):
			self.key_held["Right"] = False
		elif k in ("Down", "s", "S"):
			self.key_held["Down"] = False
		elif k in ("Up", "x", "X", "space"):
			self.key_held["Rotate"] = False

	def _input_bits(self) -> int:
		pad = self.controller.poll()
		if pad["quit"] and not self._prev_pad_quit:
			self.running = False
			self.root.destroy()
		self._prev_pad_restart = pad["restart"]
		self._prev_pad_quit = pad["quit"]

		bits = 0
		if self.key_held["Left"] or pad["left"]:
			bits |= IN_LEFT
		if self.key_held["Right"] or pad["right"]:
			bits |= IN_RIGHT
		if self.key_held["Down"] or pad["down"]:
			bits |= IN_DOWN
		if self.key_held["Rotate"] or pad["rotate"]:
			bits |= IN_ROTATE
		return bits

	def _draw_cell(self, x: int, y: int, value: int) -> None:
		x1 = self.board_x + x * self.cell
		y1 = self.board_y + y * self.cell
		x2 = x1 + self.cell
		y2 = y1 + self.cell
		color = PIECE_COLORS.get(value, "#FFFFFF")
		self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="#242424")

	def _draw_board(self) -> None:
		if self.engine is None:
			grid = [[0 for _ in range(BOARD_W)] for _ in range(VISIBLE_H)]
		else:
			grid = self.engine.render_grid()
		for y in range(VISIBLE_H):
			for x in range(BOARD_W):
				self._draw_cell(x, y, grid[y][x])

	def _draw_next_piece(self) -> None:
		if self.engine is None:
			return
		m = self.engine.mem
		mini = max(12, int(self.cell * 0.65))
		nx = self.side_x + 24
		ny = self.board_y + max(28, self.cell * 2)
		title_font = max(12, self.cell // 2)
		self.canvas.create_text(nx + 2 * mini, ny - max(18, mini), text="NEXT", fill="#f2f2f2", font=("Consolas", title_font, "bold"))
		for y in range(4):
			for x in range(4):
				x1 = nx + x * mini
				y1 = ny + y * mini
				self.canvas.create_rectangle(x1, y1, x1 + mini, y1 + mini, fill="#1a1a1a", outline="#2c2c2c")
		for bx, by in ROTATIONS[m.next_piece][0]:
			x1 = nx + bx * mini
			y1 = ny + by * mini
			self.canvas.create_rectangle(x1, y1, x1 + mini, y1 + mini, fill=PIECE_COLORS[m.next_piece + 1], outline="#2c2c2c")

	def _draw_hud(self) -> None:
		if self.engine is None:
			lvl = self.start_level
			lines = 0
			score = 0
		else:
			m = self.engine.mem
			lvl = m.level
			lines = m.total_lines
			score = m.score_display
		font_main = max(12, self.cell // 2)
		font_sub = max(10, self.cell // 3)
		x = self.side_x + 16
		y = self.board_y + max(180, self.cell * 8)
		self.canvas.create_text(x, y, anchor="nw", text=f"LEVEL  {lvl}", fill="#f2f2f2", font=("Consolas", font_main, "bold"))
		self.canvas.create_text(x, y + int(font_main * 1.7), anchor="nw", text=f"LINES  {lines}", fill="#f2f2f2", font=("Consolas", font_main, "bold"))
		self.canvas.create_text(x, y + int(font_main * 3.4), anchor="nw", text=f"SCORE  {score:06d}", fill="#f2f2f2", font=("Consolas", font_main, "bold"))
		pad_status = "Connected" if self.controller.connected else "Not found"
		self.canvas.create_text(
			x,
			y + int(font_main * 5.2),
			anchor="nw",
			text=(
				"Keyboard:\n←/→ move\n↓ soft drop\n↑ / X / Space rotate\nEsc quit\n\n"
				f"Xbox: {pad_status}\nDPad/Stick move\nA/X/RB rotate\nBack quit"
			),
			fill="#cfcfcf",
			font=("Consolas", font_sub),
		)

	def _draw_start_overlay(self, game_over: bool) -> None:
		x1 = self.board_x
		y1 = self.board_y + 4 * self.cell
		x2 = self.board_x + BOARD_W * self.cell
		y2 = y1 + 10 * self.cell
		self.canvas.create_rectangle(x1, y1, x2, y2, fill="#000000", outline="#444444", stipple="gray50")
		font_big = max(16, self.cell)
		font_mid = max(11, self.cell // 2)
		title = "GAME OVER" if game_over else "NES TETRIS"
		sub = "Pick Hz above, then click Start Again" if game_over else "Pick Hz above, then click Start"
		self.canvas.create_text((x1 + x2) // 2, y1 + int(self.cell * 2.1), text=title, fill="#ff8080" if game_over else "#f2f2f2", font=("Consolas", font_big, "bold"))
		self.canvas.create_text((x1 + x2) // 2, y1 + int(self.cell * 3.7), text=sub, fill="#f2f2f2", font=("Consolas", font_mid, "bold"))
		self.canvas.create_text((x1 + x2) // 2, y1 + int(self.cell * 5.0), text=f"Selected Hz: {self.hz_var.get()}  (tick every {self.frame_ms} ms)", fill="#d8d8d8", font=("Consolas", font_mid))

	def _draw_game_over(self) -> None:
		x1 = self.board_x
		y1 = self.board_y + 7 * self.cell
		x2 = self.board_x + BOARD_W * self.cell
		y2 = y1 + 6 * self.cell
		self.canvas.create_rectangle(x1, y1, x2, y2, fill="#000000", outline="#444444", stipple="gray50")
		font_big = max(16, self.cell)
		font_small = max(10, self.cell // 2)
		self.canvas.create_text((x1 + x2) // 2, y1 + int(self.cell * 2.0), text="GAME OVER", fill="#ff6666", font=("Consolas", font_big, "bold"))
		self.canvas.create_text((x1 + x2) // 2, y1 + int(self.cell * 3.2), text="Choose Hz and click Start Again", fill="#f2f2f2", font=("Consolas", font_small))

	def _tick(self) -> None:
		if not self.running:
			return

		input_bits = self._input_bits()
		if self.mode == "playing" and self.engine is not None:
			self.engine.step_frame(input_bits)
			if self.engine.mem.game_over:
				self._open_menu(game_over=True)

		self.canvas.delete("all")
		self._draw_board()
		self._draw_next_piece()
		self._draw_hud()
		if self.mode == "menu":
			self._draw_start_overlay(game_over=False)
		elif self.mode == "gameover":
			self._draw_start_overlay(game_over=True)

		if self.engine is None:
			self.status_var.set(
				f"Mode {self.mode.upper()} | Hz {self.tick_hz} | Xbox {'ON' if self.controller.connected else 'OFF'}"
			)
		else:
			m = self.engine.mem
			self.status_var.set(
				f"Mode {self.mode.upper()} | Hz {self.tick_hz} | Frame {m.frame_counter} | Piece {PIECE_NAMES[m.cur_piece]} | Next {PIECE_NAMES[m.next_piece]} | "
				f"Seed 0x{m.lfsr:02X} | Raw16 {m.score_raw16} | Xbox {'ON' if self.controller.connected else 'OFF'}"
			)

		if self.mode == "gameover":
			self._draw_game_over()

		self.root.after(self.frame_ms, self._tick)

	def run(self) -> None:
		self.root.mainloop()


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="NES-style Tetris simulation + playable UI")
	parser.add_argument("--proof", action="store_true", help="run deterministic digest proof and exit")
	parser.add_argument("--level", type=int, default=0, help="starting level (0-9 recommended)")
	parser.add_argument("--seed", type=lambda s: int(s, 0), default=0xA5, help="8-bit RNG seed, e.g. 0x5D")
	args = parser.parse_args()

	if args.proof:
		d1, d2 = deterministic_proof()
		print("Deterministic digest A:", d1)
		print("Deterministic digest B:", d2)
		print("Match:", d1 == d2)
	else:
		lvl = args.level
		if lvl < 0:
			lvl = 0
		app = TetrisApp(start_level=lvl, seed=args.seed)
		app.run()
