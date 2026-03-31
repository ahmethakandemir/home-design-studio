#!/usr/bin/env python3
"""
Home Design Application
A 3D home design tool using PyQt5 and OpenGL.
Features:
- 3D OpenGL rendering with lighting
- Room management (add, edit, resize)
- Furniture catalog with basic home items
- Click-to-place furniture
- Drag furniture with mouse
- Zoom with mouse wheel
- Property editing for rooms and furniture
- Home-wide resize
"""

import sys
import math
import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict, Any
from enum import Enum

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QListWidget, QListWidgetItem, QPushButton, QLabel, QGroupBox,
    QSplitter, QFrame, QInputDialog, QMessageBox, QColorDialog,
    QDoubleSpinBox, QFormLayout, QDialog, QDialogButtonBox, QLineEdit,
    QScrollArea, QComboBox, QFileDialog
)
from PyQt5.QtCore import Qt, QPoint, QSize, pyqtSignal, QTimer
from PyQt5.QtGui import QColor, QFont, QKeyEvent

from PyQt5.QtOpenGL import QGLWidget
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *


# ============================================================================
# Data Models
# ============================================================================

class FurnitureType(Enum):
    SOFA = "Sofa"
    TABLE = "Table"
    CHAIR = "Chair"
    BED = "Bed"
    WARDROBE = "Wardrobe"
    DESK = "Desk"
    LAMP = "Lamp"
    BOOKSHELF = "Bookshelf"
    CARPET = "Carpet"
    TV_STAND = "TV Stand"


@dataclass
class Furniture:
    """Represents a furniture item in the home design."""
    name: str
    furniture_type: FurnitureType
    x: float
    y: float  # height
    z: float
    width: float
    height: float
    depth: float
    color: Tuple[float, float, float] = field(default_factory=lambda: (0.6, 0.4, 0.2))
    room_id: Optional[int] = None
    group_id: Optional[int] = None  # For grouping multiple items together
    rotation: float = 0.0  # Rotation in degrees around Y axis (vertical)
    
    def get_bounds(self) -> Tuple[float, float, float, float, float, float]:
        """Get bounding box: (min_x, min_y, min_z, max_x, max_y, max_z).
        Note: For rotated items, this returns axis-aligned bounds (may be larger).
        """
        # For simplicity, return bounds of the unrotated box centered at (x,z)
        # A more accurate implementation would compute rotated bounding box
        return (
            self.x - self.width/2,
            self.y - self.height/2,
            self.z - self.depth/2,
            self.x + self.width/2,
            self.y + self.height/2,
            self.z + self.depth/2
        )


@dataclass
class Room:
    """Represents a room in the home design."""
    id: int
    name: str
    x: float  # center x
    z: float  # center z
    width: float
    depth: float
    height: float = 3.0
    color: Tuple[float, float, float] = field(default_factory=lambda: (0.9, 0.9, 0.85))
    wall_color: Tuple[float, float, float] = field(default_factory=lambda: (0.95, 0.95, 0.92))
    furniture: List[Furniture] = field(default_factory=list)
    
    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Get 2D bounds on floor: (min_x, min_z, max_x, max_z)"""
        return (
            self.x - self.width/2,
            self.z - self.depth/2,
            self.x + self.width/2,
            self.z + self.depth/2
        )
    
    def contains_point(self, x: float, z: float) -> bool:
        """Check if a point is inside this room."""
        min_x, min_z, max_x, max_z = self.get_bounds()
        return min_x <= x <= max_x and min_z <= z <= max_z


# ============================================================================
# OpenGL 3D Widget
# ============================================================================

class HomeDesignGLWidget(QGLWidget):
    """3D OpenGL widget for home design visualization."""
    
    furniture_selected = pyqtSignal(object)  # Signal when furniture is selected
    room_selected = pyqtSignal(object)  # Signal when room is selected
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(800, 600)
        self.setFocusPolicy(Qt.StrongFocus)  # Allow key events
        self.setMouseTracking(True)  # Track mouse even without button press (for free look)
        
        # Camera parameters
        self.camera_distance = 15.0
        self.camera_rotation_x = 30.0  # pitch
        self.camera_rotation_y = 45.0  # yaw
        self.camera_target = [0.0, 0.0, 0.0]
        
        # Mouse interaction
        self.last_mouse_pos = QPoint()
        self.dragging = False
        self.rotating = False
        self.panning = False
        self.placing_furniture = None  # FurnitureType if placing
        
        # Data
        self.rooms: List[Room] = []
        self.furniture_items: List[Furniture] = []
        self.selected_furniture: Optional[Furniture] = None
        self.selected_room: Optional[Room] = None
        self.selected_group_items: List[Furniture] = []  # All items in same group as selected
        self.dragged_furniture: Optional[Furniture] = None
        self.drag_offset = (0.0, 0.0, 0.0)
        
        # Home scale factor
        self.home_scale = 1.0
        
        # Interaction mode
        self.mode = "select"  # "select", "place"
        
        # Grid
        self.show_grid = True
        self.grid_size = 1.0
        
        # Free look mode (FPS-style camera)
        self.free_look_mode = False
        self.keys_pressed = set()  # Track held keys for WASD movement
        self.free_look_sensitivity = 0.15  # Mouse look sensitivity
        self.move_speed = 0.3  # Units per tick
        
        # Timer for smooth WASD movement
        self.move_timer = QTimer(self)
        self.move_timer.setInterval(16)  # ~60 FPS
        self.move_timer.timeout.connect(self._process_movement)
        
    def initializeGL(self):
        """Initialize OpenGL settings."""
        glClearColor(0.1, 0.1, 0.15, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glEnable(GL_NORMALIZE)
        
        # Set up lighting
        glLightfv(GL_LIGHT0, GL_POSITION, [10.0, 15.0, 10.0, 1.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.3, 0.3, 0.3, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.8, 0.8, 0.8, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [0.5, 0.5, 0.5, 1.0])
        
        # Material defaults
        glMaterialfv(GL_FRONT, GL_SPECULAR, [0.3, 0.3, 0.3, 1.0])
        glMaterialf(GL_FRONT, GL_SHININESS, 30.0)
        
        glShadeModel(GL_SMOOTH)
        
    def resizeGL(self, width, height):
        """Handle window resize."""
        if height == 0:
            height = 1
        glViewport(0, 0, width, height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45.0, width / height, 0.1, 1000.0)
        glMatrixMode(GL_MODELVIEW)
        
    def paintGL(self):
        """Render the scene."""
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        
        # Set up camera
        self.setup_camera()
        
        # Draw grid
        if self.show_grid:
            self.draw_grid()
        
        # Draw axis indicator
        self.draw_axes()
        
        # Draw rooms
        for room in self.rooms:
            self.draw_room(room)
        
        # Draw furniture
        for furniture in self.furniture_items:
            self.draw_furniture(furniture)
            
        # Draw selection highlight (also for grouped items)
        if self.selected_furniture:
            self.draw_selection_highlight(self.selected_furniture)
            # Highlight all grouped items
            for f in self.selected_group_items:
                if f is not self.selected_furniture:
                    self.draw_selection_highlight(f)
        elif self.selected_room:
            self.draw_room_highlight(self.selected_room)
            
    def setup_camera(self):
        """Set up the camera view matrix."""
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        
        # Convert spherical to Cartesian
        rad_x = math.radians(self.camera_rotation_x)
        rad_y = math.radians(self.camera_rotation_y)
        
        cam_x = self.camera_distance * math.cos(rad_x) * math.sin(rad_y)
        cam_y = self.camera_distance * math.sin(rad_x)
        cam_z = self.camera_distance * math.cos(rad_x) * math.cos(rad_y)
        
        cam_x += self.camera_target[0]
        cam_y += self.camera_target[1]
        cam_z += self.camera_target[2]
        
        gluLookAt(
            cam_x, cam_y, cam_z,
            self.camera_target[0], self.camera_target[1], self.camera_target[2],
            0, 1, 0
        )
        
    def draw_grid(self):
        """Draw a grid on the floor."""
        glDisable(GL_LIGHTING)
        glColor3f(0.3, 0.3, 0.35)
        glLineWidth(1.0)
        
        glBegin(GL_LINES)
        grid_range = 20
        for i in range(-grid_range, grid_range + 1):
            # Lines along X
            glVertex3f(i * self.grid_size, 0.001, -grid_range * self.grid_size)
            glVertex3f(i * self.grid_size, 0.001, grid_range * self.grid_size)
            # Lines along Z
            glVertex3f(-grid_range * self.grid_size, 0.001, i * self.grid_size)
            glVertex3f(grid_range * self.grid_size, 0.001, i * self.grid_size)
        glEnd()
        
        glEnable(GL_LIGHTING)
        
    def draw_axes(self):
        """Draw XYZ axes indicator."""
        glDisable(GL_LIGHTING)
        glLineWidth(2.0)
        
        glBegin(GL_LINES)
        # X axis - Red
        glColor3f(1.0, 0.0, 0.0)
        glVertex3f(0, 0, 0)
        glVertex3f(2, 0, 0)
        # Y axis - Green
        glColor3f(0.0, 1.0, 0.0)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 2, 0)
        # Z axis - Blue
        glColor3f(0.0, 0.0, 1.0)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 0, 2)
        glEnd()
        
        glEnable(GL_LIGHTING)
        
    def draw_room(self, room: Room):
        """Draw a room with floor and walls."""
        min_x, min_z, max_x, max_z = room.get_bounds()
        h = room.height
        
        # Draw floor
        glColor3f(*room.color)
        glBegin(GL_QUADS)
        glNormal3f(0, 1, 0)
        glVertex3f(min_x, 0, min_z)
        glVertex3f(max_x, 0, min_z)
        glVertex3f(max_x, 0, max_z)
        glVertex3f(min_x, 0, max_z)
        glEnd()
        
        # Draw walls
        glColor3f(*room.wall_color)
        
        # Wall 1 (front, +Z)
        glBegin(GL_QUADS)
        glNormal3f(0, 0, 1)
        glVertex3f(min_x, 0, max_z)
        glVertex3f(max_x, 0, max_z)
        glVertex3f(max_x, h, max_z)
        glVertex3f(min_x, h, max_z)
        glEnd()
        
        # Wall 2 (back, -Z)
        glBegin(GL_QUADS)
        glNormal3f(0, 0, -1)
        glVertex3f(max_x, 0, min_z)
        glVertex3f(min_x, 0, min_z)
        glVertex3f(min_x, h, min_z)
        glVertex3f(max_x, h, min_z)
        glEnd()
        
        # Wall 3 (left, -X)
        glBegin(GL_QUADS)
        glNormal3f(-1, 0, 0)
        glVertex3f(min_x, 0, min_z)
        glVertex3f(min_x, 0, max_z)
        glVertex3f(min_x, h, max_z)
        glVertex3f(min_x, h, min_z)
        glEnd()
        
        # Wall 4 (right, +X)
        glBegin(GL_QUADS)
        glNormal3f(1, 0, 0)
        glVertex3f(max_x, 0, max_z)
        glVertex3f(max_x, 0, min_z)
        glVertex3f(max_x, h, min_z)
        glVertex3f(max_x, h, max_z)
        glEnd()
        
        # Draw room label
        self.draw_text_3d(room.name, room.x, h + 0.5, room.z)
        
    def draw_furniture(self, furniture: Furniture):
        """Draw a furniture item as a colored box with optional rotation."""
        glPushMatrix()
        glTranslatef(furniture.x, furniture.y, furniture.z)
        
        # Apply rotation around Y axis (vertical) if non-zero
        if furniture.rotation != 0:
            glRotatef(furniture.rotation, 0, 1, 0)
        
        # Set material color
        r, g, b = furniture.color
        glColor3f(r, g, b)
        
        # Draw main box
        self.draw_box(furniture.width, furniture.height, furniture.depth)
        
        # Draw a label above the furniture
        self.draw_text_3d(furniture.name, 0, furniture.height/2 + 0.5, 0)
        
        glPopMatrix()
        
    def draw_box(self, w, h, d):
        """Draw a box centered at origin."""
        hw, hh, hd = w/2, h/2, d/2
        
        glBegin(GL_QUADS)
        
        # Front face (+Z)
        glNormal3f(0, 0, 1)
        glVertex3f(-hw, -hh, hd)
        glVertex3f(hw, -hh, hd)
        glVertex3f(hw, hh, hd)
        glVertex3f(-hw, hh, hd)
        
        # Back face (-Z)
        glNormal3f(0, 0, -1)
        glVertex3f(hw, -hh, -hd)
        glVertex3f(-hw, -hh, -hd)
        glVertex3f(-hw, hh, -hd)
        glVertex3f(hw, hh, -hd)
        
        # Left face (-X)
        glNormal3f(-1, 0, 0)
        glVertex3f(-hw, -hh, -hd)
        glVertex3f(-hw, -hh, hd)
        glVertex3f(-hw, hh, hd)
        glVertex3f(-hw, hh, -hd)
        
        # Right face (+X)
        glNormal3f(1, 0, 0)
        glVertex3f(hw, -hh, hd)
        glVertex3f(hw, -hh, -hd)
        glVertex3f(hw, hh, -hd)
        glVertex3f(hw, hh, hd)
        
        # Top face (+Y)
        glNormal3f(0, 1, 0)
        glVertex3f(-hw, hh, hd)
        glVertex3f(hw, hh, hd)
        glVertex3f(hw, hh, -hd)
        glVertex3f(-hw, hh, -hd)
        
        # Bottom face (-Y)
        glNormal3f(0, -1, 0)
        glVertex3f(-hw, -hh, -hd)
        glVertex3f(hw, -hh, -hd)
        glVertex3f(hw, -hh, hd)
        glVertex3f(-hw, -hh, hd)
        
        glEnd()
        
    def draw_selection_highlight(self, furniture: Furniture):
        """Draw a highlight around selected furniture."""
        glPushMatrix()
        glTranslatef(furniture.x, furniture.y, furniture.z)
        
        glDisable(GL_LIGHTING)
        glColor3f(1.0, 1.0, 0.0)  # Yellow highlight
        glLineWidth(2.0)
        
        hw, hh, hd = furniture.width/2 + 0.05, furniture.height/2 + 0.05, furniture.depth/2 + 0.05
        
        # Draw wireframe box
        glBegin(GL_LINE_LOOP)
        glVertex3f(-hw, -hh, hd)
        glVertex3f(hw, -hh, hd)
        glVertex3f(hw, hh, hd)
        glVertex3f(-hw, hh, hd)
        glEnd()
        
        glBegin(GL_LINE_LOOP)
        glVertex3f(-hw, -hh, -hd)
        glVertex3f(hw, -hh, -hd)
        glVertex3f(hw, hh, -hd)
        glVertex3f(-hw, hh, -hd)
        glEnd()
        
        glBegin(GL_LINES)
        glVertex3f(-hw, -hh, -hd)
        glVertex3f(-hw, -hh, hd)
        glVertex3f(hw, -hh, -hd)
        glVertex3f(hw, -hh, hd)
        glVertex3f(-hw, hh, -hd)
        glVertex3f(-hw, hh, hd)
        glVertex3f(hw, hh, -hd)
        glVertex3f(hw, hh, hd)
        glEnd()
        
        glEnable(GL_LIGHTING)
        glPopMatrix()
        
    def draw_room_highlight(self, room: Room):
        """Draw a highlight around selected room."""
        glDisable(GL_LIGHTING)
        glColor3f(0.0, 1.0, 1.0)  # Cyan highlight
        glLineWidth(3.0)
        
        min_x, min_z, max_x, max_z = room.get_bounds()
        h = room.height + 0.1
        
        glBegin(GL_LINE_LOOP)
        glVertex3f(min_x, 0, min_z)
        glVertex3f(max_x, 0, min_z)
        glVertex3f(max_x, 0, max_z)
        glVertex3f(min_x, 0, max_z)
        glEnd()
        
        glBegin(GL_LINE_LOOP)
        glVertex3f(min_x, h, min_z)
        glVertex3f(max_x, h, min_z)
        glVertex3f(max_x, h, max_z)
        glVertex3f(min_x, h, max_z)
        glEnd()
        
        glBegin(GL_LINES)
        glVertex3f(min_x, 0, min_z)
        glVertex3f(min_x, h, min_z)
        glVertex3f(max_x, 0, min_z)
        glVertex3f(max_x, h, min_z)
        glVertex3f(max_x, 0, max_z)
        glVertex3f(max_x, h, max_z)
        glVertex3f(min_x, 0, max_z)
        glVertex3f(min_x, h, max_z)
        glEnd()
        
        glEnable(GL_LIGHTING)
        
    def draw_text_3d(self, text, x, y, z):
        """Draw 3D text label (simplified - uses points for visibility)."""
        glDisable(GL_LIGHTING)
        glColor3f(1.0, 1.0, 1.0)
        
        # Simple text representation using small lines
        glPointSize(3.0)
        glBegin(GL_POINTS)
        glVertex3f(x, y, z)
        glEnd()
        
        glEnable(GL_LIGHTING)
        
    # ========================================================================
    # Mouse Interaction
    # ========================================================================
    
    def mousePressEvent(self, event):
        """Handle mouse press events."""
        self.last_mouse_pos = event.pos()
        
        if event.button() == Qt.LeftButton:
            if self.mode == "place" and self.placing_furniture:
                # Place furniture at clicked position
                self.place_furniture_at_click(event.pos())
                self.mode = "select"
                self.placing_furniture = None
                self.setCursor(Qt.ArrowCursor)
                self.update()
            else:
                # Try to select furniture or room
                picked = self.pick_object(event.pos())
                if picked:
                    if isinstance(picked, Furniture):
                        self.selected_furniture = picked
                        self.selected_room = None
                        self.furniture_selected.emit(picked)
                        # Handle grouping: select all items in same group
                        if picked.group_id is not None:
                            self.selected_group_items = [f for f in self.furniture_items 
                                                         if f.group_id == picked.group_id]
                        else:
                            self.selected_group_items = []
                        # Start dragging the furniture
                        self.dragged_furniture = picked
                        ray_origin, ray_dir = self.get_ray(event.pos())
                        if abs(ray_dir[1]) > 1e-8:
                            t = -ray_origin[1] / ray_dir[1]
                            if t > 0:
                                # Calculate offset from furniture center to click point
                                click_x = ray_origin[0] + t * ray_dir[0]
                                click_z = ray_origin[2] + t * ray_dir[2]
                                self.drag_offset = (picked.x - click_x, 0, picked.z - click_z)
                    elif isinstance(picked, Room):
                        self.selected_room = picked
                        self.selected_furniture = None
                        self.room_selected.emit(picked)
                else:
                    self.selected_furniture = None
                    self.selected_room = None
                self.update()
                
        elif event.button() == Qt.MiddleButton:
            self.panning = True
        elif event.button() == Qt.RightButton:
            self.rotating = True
            
    def mouseMoveEvent(self, event):
        """Handle mouse move events."""
        dx = event.x() - self.last_mouse_pos.x()
        dy = event.y() - self.last_mouse_pos.y()
        
        # Free look mode: mouse always rotates camera (FPS-style, infinite)
        if self.free_look_mode:
            # Invert horizontal: user wants right/left reversed
            self.camera_rotation_y -= dx * self.free_look_sensitivity  # Inverted!
            # Vertical (pitch): normal up/down
            self.camera_rotation_x += dy * self.free_look_sensitivity
            # Allow full 360 pitch freedom (uncomment to limit):
            # self.camera_rotation_x = max(-89, min(89, self.camera_rotation_x))
            
            self.update()
            # Warp cursor back to center for infinite rotation
            center = getattr(self, '_free_look_center', QPoint(self.width()//2, self.height()//2))
            # Only warp if we have a valid center
            if hasattr(self, '_free_look_center'):
                from PyQt5.QtGui import QCursor
                QCursor.setPos(self.mapToGlobal(center))
                self.last_mouse_pos = center
            else:
                self.last_mouse_pos = event.pos()
            return
            
        if self.rotating:
            self.camera_rotation_y += dx * 0.5
            self.camera_rotation_x += dy * 0.5
            self.camera_rotation_x = max(-89, min(89, self.camera_rotation_x))
            self.update()
            
        elif self.panning:
            # Pan camera target
            rad_y = math.radians(self.camera_rotation_y)
            move_x = dx * 0.02
            move_z = dy * 0.02
            
            self.camera_target[0] -= move_x * math.cos(rad_y)
            self.camera_target[2] += move_x * math.sin(rad_y)
            self.camera_target[1] += move_z
            self.update()
            
        elif self.dragged_furniture and self.mode == "select":
            # Drag furniture
            self.drag_furniture(event.pos())
            self.update()
            
        self.last_mouse_pos = event.pos()
        
    def mouseReleaseEvent(self, event):
        """Handle mouse release events."""
        self.rotating = False
        self.panning = False
        
        if self.dragged_furniture:
            self.dragged_furniture = None
            self.update()
            
    def wheelEvent(self, event):
        """Handle mouse wheel for zooming."""
        delta = event.angleDelta().y()
        self.camera_distance -= delta * 0.01
        self.camera_distance = max(3.0, min(50.0, self.camera_distance))
        self.update()
        
    # ========================================================================
    # Free Look Mode (FPS-style WASD + Mouse)
    # ========================================================================
    
    def keyPressEvent(self, event: QKeyEvent):
        """Handle key press for free look mode and toggles."""
        key = event.key()
        
        # Toggle free look mode with F key
        if key == Qt.Key_F:
            self.toggle_free_look()
            return
            
        # Track movement keys
        if key in (Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D, Qt.Key_Q, Qt.Key_E,
                   Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right):
            self.keys_pressed.add(key)
            if self.free_look_mode and not self.move_timer.isActive():
                self.move_timer.start()
            event.accept()
            return
            
        # Escape exits free look mode
        if key == Qt.Key_Escape and self.free_look_mode:
            self.set_free_look(False)
            event.accept()
            return
            
        super().keyPressEvent(event)
        
    def keyReleaseEvent(self, event: QKeyEvent):
        """Handle key release."""
        key = event.key()
        if key in self.keys_pressed:
            self.keys_pressed.discard(key)
            # Stop timer if no movement keys held
            if not any(k in self.keys_pressed for k in (Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D, Qt.Key_Q, Qt.Key_E)):
                self.move_timer.stop()
            event.accept()
            return
        super().keyReleaseEvent(event)
        
    def _process_movement(self):
        """Called by timer to process WASD movement."""
        if not self.free_look_mode or not self.keys_pressed:
            return
            
        # Compute forward/right vectors from current rotation
        rad_x = math.radians(self.camera_rotation_x)
        rad_y = math.radians(self.camera_rotation_y)
        
        # Forward direction (where camera looks)
        forward_x = math.cos(rad_x) * math.sin(rad_y)
        forward_y = math.sin(rad_x)
        forward_z = math.cos(rad_x) * math.cos(rad_y)
        
        # Right direction (perpendicular to forward, flat on XZ)
        right_x = math.cos(rad_y)
        right_z = -math.sin(rad_y)
        
        # Up direction
        up_x, up_y, up_z = 0, 1, 0
        
        move_x = 0.0
        move_y = 0.0
        move_z = 0.0
        
        speed = self.move_speed
        
        # Note: W/S are inverted per user request (W=backward, S=forward)
        if Qt.Key_W in self.keys_pressed or Qt.Key_Up in self.keys_pressed:
            # W = move backward (opposite of look direction)
            move_x -= forward_x * speed
            move_y -= forward_y * speed
            move_z -= forward_z * speed
        if Qt.Key_S in self.keys_pressed or Qt.Key_Down in self.keys_pressed:
            # S = move forward (in look direction)
            move_x += forward_x * speed
            move_y += forward_y * speed
            move_z += forward_z * speed
        if Qt.Key_A in self.keys_pressed or Qt.Key_Left in self.keys_pressed:
            move_x -= right_x * speed
            move_z -= right_z * speed
        if Qt.Key_D in self.keys_pressed or Qt.Key_Right in self.keys_pressed:
            move_x += right_x * speed
            move_z += right_z * speed
        if Qt.Key_Q in self.keys_pressed:
            move_y -= speed  # Down
        if Qt.Key_E in self.keys_pressed:
            move_y += speed  # Up
            
        # Move camera target (and implicitly the camera since it's relative)
        self.camera_target[0] += move_x
        self.camera_target[1] += move_y
        self.camera_target[2] += move_z
        
        self.update()
        
    def toggle_free_look(self):
        """Toggle free look mode on/off."""
        self.set_free_look(not self.free_look_mode)
        
    def set_free_look(self, enabled: bool):
        """Enable or disable free look mode.
        
        In free look mode:
        - Cursor is hidden for FPS-style infinite rotation
        - Mouse moves camera look direction continuously (no edge limits)
        - WASD/QE move the camera
        - F or Esc to exit
        """
        self.free_look_mode = enabled
        if enabled:
            self.setCursor(Qt.BlankCursor)  # Hide cursor completely
            self.grabKeyboard()
            self.move_timer.start()
            # Store center for cursor warping
            self._free_look_center = QPoint(self.width() // 2, self.height() // 2)
            self.status_message("Free Look: ON (WASD move, Mouse look, F/Esc exit)")
        else:
            self.setCursor(Qt.ArrowCursor)
            self.releaseKeyboard()
            self.move_timer.stop()
            self.keys_pressed.clear()
            self.status_message("Free Look: OFF")
        self.update()
        
    def status_message(self, msg: str):
        """Emit a status message (to be handled by main window if connected)."""
        # Try to notify parent if it has a status bar
        parent = self.parent()
        while parent is not None:
            if hasattr(parent, 'status_bar'):
                parent.status_bar.showMessage(msg)
                break
            parent = parent.parent()
            
    def pick_object(self, pos: QPoint) -> Optional[object]:
        """Pick object at mouse position using ray casting."""
        # Get ray in world space
        ray_origin, ray_dir = self.get_ray(pos)
        
        # Check furniture first (closer objects)
        min_dist = float('inf')
        picked = None
        
        for furniture in self.furniture_items:
            dist = self.ray_box_intersection(ray_origin, ray_dir, furniture)
            if dist is not None and dist < min_dist:
                min_dist = dist
                picked = furniture
                
        if picked:
            return picked
            
        # Check rooms
        for room in self.rooms:
            dist = self.ray_room_intersection(ray_origin, ray_dir, room)
            if dist is not None and dist < min_dist:
                min_dist = dist
                picked = room
                
        return picked
        
    def get_ray(self, pos: QPoint) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Get ray origin and direction from mouse position."""
        # Get viewport
        viewport = glGetIntegerv(GL_VIEWPORT)
        
        # Get modelview and projection matrices
        modelview = glGetDoublev(GL_MODELVIEW_MATRIX)
        projection = glGetDoublev(GL_PROJECTION_MATRIX)
        
        # Unproject near and far points
        near = gluUnProject(pos.x(), viewport[3] - pos.y(), 0.0, modelview, projection, viewport)
        far = gluUnProject(pos.x(), viewport[3] - pos.y(), 1.0, modelview, projection, viewport)
        
        # Ray origin and direction
        origin = near
        direction = (
            far[0] - near[0],
            far[1] - near[1],
            far[2] - near[2]
        )
        
        # Normalize direction
        length = math.sqrt(sum(d*d for d in direction))
        if length > 0:
            direction = (direction[0]/length, direction[1]/length, direction[2]/length)
            
        return origin, direction
        
    def ray_box_intersection(self, origin, direction, furniture: Furniture) -> Optional[float]:
        """Check ray-box intersection, return distance or None."""
        min_x, min_y, min_z, max_x, max_y, max_z = furniture.get_bounds()
        
        # Slab method for AABB ray intersection
        t_min = float('-inf')
        t_max = float('inf')
        
        for i in range(3):
            if abs(direction[i]) < 1e-8:
                if origin[i] < (min_x, min_y, min_z)[i] or origin[i] > (max_x, max_y, max_z)[i]:
                    return None
            else:
                t1 = ((min_x, min_y, min_z)[i] - origin[i]) / direction[i]
                t2 = ((max_x, max_y, max_z)[i] - origin[i]) / direction[i]
                
                if t1 > t2:
                    t1, t2 = t2, t1
                    
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                
                if t_min > t_max:
                    return None
                    
        if t_max < 0:
            return None
            
        return max(t_min, 0)
        
    def ray_room_intersection(self, origin, direction, room: Room) -> Optional[float]:
        """Check ray-room floor intersection."""
        # Simple floor plane intersection (y=0)
        if abs(direction[1]) < 1e-8:
            return None
            
        t = -origin[1] / direction[1]
        if t < 0:
            return None
            
        x = origin[0] + t * direction[0]
        z = origin[2] + t * direction[2]
        
        min_x, min_z, max_x, max_z = room.get_bounds()
        if min_x <= x <= max_x and min_z <= z <= max_z:
            return t
            
        return None
        
    def place_furniture_at_click(self, pos: QPoint):
        """Place furniture at clicked position."""
        if not self.placing_furniture:
            return
            
        ray_origin, ray_dir = self.get_ray(pos)
        
        # Find intersection with floor (y=0 plane)
        if abs(ray_dir[1]) < 1e-8:
            return
            
        t = -ray_origin[1] / ray_dir[1]
        if t < 0:
            return
            
        x = ray_origin[0] + t * ray_dir[0]
        z = ray_origin[2] + t * ray_dir[2]
        
        # Find which room this is in
        target_room = None
        for room in self.rooms:
            if room.contains_point(x, z):
                target_room = room
                break
                
        if not target_room:
            QMessageBox.warning(self, "Placement Error", "Click inside a room to place furniture!")
            return
            
        # Create furniture with default size based on type
        furniture = self.create_furniture(self.placing_furniture, x, 0, z)
        furniture.room_id = target_room.id
        self.furniture_items.append(furniture)
        
        # Auto-select the new furniture
        self.selected_furniture = furniture
        self.furniture_selected.emit(furniture)
        
        # Note: update_furniture_list() is called by the main window via furniture_selected signal
        
    def create_furniture(self, ftype: FurnitureType, x: float, y: float, z: float) -> Furniture:
        """Create a furniture item with default properties.
        
        If y <= 0, auto-calculate y based on furniture type (for initial placement).
        If y > 0, use the passed y value (user-set via properties dialog).
        """
        defaults = {
            FurnitureType.SOFA: (1.8, 0.8, 0.9, (0.4, 0.3, 0.2)),
            FurnitureType.TABLE: (1.2, 0.75, 1.2, (0.5, 0.3, 0.1)),
            FurnitureType.CHAIR: (0.5, 0.9, 0.5, (0.3, 0.2, 0.1)),
            FurnitureType.BED: (2.0, 0.6, 1.6, (0.6, 0.4, 0.3)),
            FurnitureType.WARDROBE: (1.0, 2.0, 0.6, (0.4, 0.3, 0.2)),
            FurnitureType.DESK: (1.4, 0.75, 0.7, (0.5, 0.4, 0.2)),
            FurnitureType.LAMP: (0.3, 1.5, 0.3, (0.9, 0.9, 0.8)),
            FurnitureType.BOOKSHELF: (0.8, 2.0, 0.4, (0.4, 0.3, 0.2)),
            FurnitureType.CARPET: (2.0, 0.05, 1.5, (0.6, 0.2, 0.2)),
            FurnitureType.TV_STAND: (1.6, 0.5, 0.5, (0.2, 0.2, 0.2)),
        }
        
        w, h, d, color = defaults.get(ftype, (1.0, 1.0, 1.0, (0.5, 0.5, 0.5)))
        
        # Only auto-calculate y if not explicitly set (y <= 0 means "auto-place")
        if y <= 0:
            if ftype == FurnitureType.CARPET:
                y = 0.025  # Carpets sit on floor
            elif ftype == FurnitureType.LAMP:
                y = h / 2  # Lamps stand up
            else:
                y = h / 2  # Center height (sitting on floor)
            
        return Furniture(
            name=ftype.value,
            furniture_type=ftype,
            x=x,
            y=y,
            z=z,
            width=w,
            height=h,
            depth=d,
            color=color
        )
        
    def drag_furniture(self, pos: QPoint):
        """Drag furniture to new position. If furniture is grouped, move all in group together."""
        if not self.dragged_furniture:
            return
            
        ray_origin, ray_dir = self.get_ray(pos)
        
        # Find intersection with floor plane
        if abs(ray_dir[1]) < 1e-8:
            return
            
        t = -ray_origin[1] / ray_dir[1]
        if t < 0:
            return
            
        new_x = ray_origin[0] + t * ray_dir[0] + self.drag_offset[0]
        new_z = ray_origin[2] + t * ray_dir[2] + self.drag_offset[2]
        
        # Compute delta from current position
        dx = new_x - self.dragged_furniture.x
        dz = new_z - self.dragged_furniture.z
        
        # Determine target room for clamping (if any)
        target_room = None
        if self.dragged_furniture.room_id is not None:
            for room in self.rooms:
                if room.id == self.dragged_furniture.room_id:
                    target_room = room
                    break
                    
        # Move the dragged furniture
        if target_room:
            min_x, min_z, max_x, max_z = target_room.get_bounds()
            margin = 0.1
            new_x = max(min_x + margin, min(max_x - margin, new_x))
            new_z = max(min_z + margin, min(max_z - margin, new_z))
            dx = new_x - self.dragged_furniture.x
            dz = new_z - self.dragged_furniture.z
            
        self.dragged_furniture.x = new_x
        self.dragged_furniture.z = new_z
        
        # If grouped, move all other items in the group by the same delta
        if self.selected_group_items:
            for f in self.selected_group_items:
                if f is not self.dragged_furniture:
                    f.x += dx
                    f.z += dz
        
    def start_placing_furniture(self, ftype: FurnitureType):
        """Start placing furniture mode."""
        self.mode = "place"
        self.placing_furniture = ftype
        self.setCursor(Qt.CrossCursor)
        
    def cancel_placement(self):
        """Cancel furniture placement."""
        self.mode = "select"
        self.placing_furniture = None
        self.setCursor(Qt.ArrowCursor)
        
    def start_dragging(self, furniture: Furniture):
        """Start dragging furniture."""
        self.dragged_furniture = furniture
        self.drag_offset = (0, 0, 0)
        
    def set_home_scale(self, scale: float):
        """Scale the entire home."""
        self.home_scale = scale
        # Scale all rooms and furniture
        for room in self.rooms:
            room.x *= scale
            room.z *= scale
            room.width *= scale
            room.depth *= scale
            room.height *= scale
            
        for furniture in self.furniture_items:
            furniture.x *= scale
            furniture.y *= scale
            furniture.z *= scale
            furniture.width *= scale
            furniture.height *= scale
            furniture.depth *= scale
            
        self.update()
        
    def add_room(self, room: Room):
        """Add a room to the scene."""
        self.rooms.append(room)
        self.update()
        
    def remove_room(self, room: Room):
        """Remove a room and its furniture."""
        # Remove furniture in this room
        self.furniture_items = [f for f in self.furniture_items if f.room_id != room.id]
        
        if self.selected_room == room:
            self.selected_room = None
            
        self.rooms.remove(room)
        self.update()
        
    def remove_furniture(self, furniture: Furniture):
        """Remove furniture from scene."""
        if furniture in self.furniture_items:
            self.furniture_items.remove(furniture)
            if self.selected_furniture == furniture:
                self.selected_furniture = None
            self.update()
            
    def clear_all(self):
        """Clear all rooms and furniture."""
        self.rooms.clear()
        self.furniture_items.clear()
        self.selected_furniture = None
        self.selected_room = None
        self.selected_group_items.clear()
        self.update()
        
    # ========================================================================
    # Auto-Arrange (Bin Packing along walls)
    # ========================================================================
    
    def auto_arrange_room_walls(self, room):
        """Arrange furniture in 'room' along its walls (perimeter packing).
        
        Algorithm:
        - Collect all furniture belonging to this room
        - Sort by size (largest first) for better wall placement
        - For each item, try placing against each wall (left/right/back/front)
        - Slide along wall to find first non-overlapping position
        - If no wall position found, place at center as fallback
        """
        # Get room bounds
        min_x, min_z, max_x, max_z = room.get_bounds()
        room_center_x = room.x
        room_center_z = room.z
        
        # Collect furniture in this room
        room_furniture = [f for f in self.furniture_items if f.room_id == room.id]
        if not room_furniture:
            return
        
        # Sort by area (largest first)
        room_furniture.sort(key=lambda f: f.width * f.depth, reverse=True)
        
        # Track occupied rectangles for collision (x, z, w, d)
        occupied = []
        
        def rects_overlap(x1, z1, w1, d1, x2, z2, w2, d2, margin=0.05):
            """Check if two axis-aligned rectangles overlap (with margin)."""
            return not (x1 + w1/2 + margin < x2 - w2/2 or
                        x1 - w1/2 - margin > x2 + w2/2 or
                        z1 + d1/2 + margin < z2 - d2/2 or
                        z1 - d1/2 - margin > z2 + d2/2)
        
        def can_place(x, z, w, d):
            """Check if item at (x,z) with size (w,d) fits without overlapping."""
            for ox, oz, ow, od in occupied:
                if rects_overlap(x, z, w, d, ox, oz, ow, od):
                    return False
            return True
        
        def try_wall(wall_name, item):
            """Try placing item against a wall. Return (x,z) or None."""
            w, d = item.width, item.depth
            wall_margin = 0.1  # gap from wall
            
            if wall_name == "left":
                # Left wall: x near min_x, slide along z
                base_x = min_x + wall_margin + w/2
                for z_pos in [min_z + d/2 + wall_margin, max_z - d/2 - wall_margin] + \
                             [room_center_z + i*0.3 for i in range(-int((max_z-min_z)/0.6), int((max_z-min_z)/0.6)+1)]:
                    z_pos = max(min_z + d/2 + wall_margin, min(max_z - d/2 - wall_margin, z_pos))
                    if can_place(base_x, z_pos, w, d):
                        return (base_x, z_pos)
            elif wall_name == "right":
                base_x = max_x - wall_margin - w/2
                for z_pos in [min_z + d/2 + wall_margin, max_z - d/2 - wall_margin] + \
                             [room_center_z + i*0.3 for i in range(-int((max_z-min_z)/0.6), int((max_z-min_z)/0.6)+1)]:
                    z_pos = max(min_z + d/2 + wall_margin, min(max_z - d/2 - wall_margin, z_pos))
                    if can_place(base_x, z_pos, w, d):
                        return (base_x, z_pos)
            elif wall_name == "back":
                # Back wall: z near min_z (smaller z)
                base_z = min_z + wall_margin + d/2
                for x_pos in [min_x + w/2 + wall_margin, max_x - w/2 - wall_margin] + \
                             [room_center_x + i*0.3 for i in range(-int((max_x-min_x)/0.6), int((max_x-min_x)/0.6)+1)]:
                    x_pos = max(min_x + w/2 + wall_margin, min(max_x - w/2 - wall_margin, x_pos))
                    if can_place(x_pos, base_z, w, d):
                        return (x_pos, base_z)
            elif wall_name == "front":
                # Front wall: z near max_z (larger z)
                base_z = max_z - wall_margin - d/2
                for x_pos in [min_x + w/2 + wall_margin, max_x - w/2 - wall_margin] + \
                             [room_center_x + i*0.3 for i in range(-int((max_x-min_x)/0.6), int((max_x-min_x)/0.6)+1)]:
                    x_pos = max(min_x + w/2 + wall_margin, min(max_x - w/2 - wall_margin, x_pos))
                    if can_place(x_pos, base_z, w, d):
                        return (x_pos, base_z)
            return None
        
        # Place each item
        for item in room_furniture:
            placed = False
            # Try each wall
            for wall in ["left", "right", "back", "front"]:
                pos = try_wall(wall, item)
                if pos:
                    item.x, item.z = pos
                    occupied.append((item.x, item.z, item.width, item.depth))
                    placed = True
                    break
            if not placed:
                # Fallback: place at center (may overlap but gives a position)
                item.x = room_center_x
                item.z = room_center_z
                # Still record for future overlap checks
                occupied.append((item.x, item.z, item.width, item.depth))
        
        self.update()
        
    def auto_arrange_all_rooms(self):
        """Auto-arrange furniture in all rooms."""
        for room in self.rooms:
            self.auto_arrange_room_walls(room)
        
    # ========================================================================
    # Grouping
    # ========================================================================
    
    def group_selected(self):
        """Group all currently selected furniture items together."""
        if not self.selected_furniture:
            return
        # If already grouped, use existing group_id; otherwise create new
        if self.selected_furniture.group_id is not None:
            group_id = self.selected_furniture.group_id
        else:
            # Find a new unique group_id
            existing_ids = set(f.group_id for f in self.furniture_items if f.group_id is not None)
            group_id = 1
            while group_id in existing_ids:
                group_id += 1
            # Assign to selected furniture
            self.selected_furniture.group_id = group_id
            
        # Also assign to all in selected_group_items
        for f in self.selected_group_items:
            f.group_id = group_id
            
        self.update()
        
    def ungroup_selected(self):
        """Ungroup the selected furniture (remove from any group)."""
        if not self.selected_furniture:
            return
        gid = self.selected_furniture.group_id
        if gid is None:
            return
        # Remove group_id from all furniture with this group
        for f in self.furniture_items:
            if f.group_id == gid:
                f.group_id = None
        self.selected_group_items.clear()
        self.update()


# ============================================================================
# Room Dialog
# ============================================================================

class RoomDialog(QDialog):
    """Dialog for creating/editing rooms."""
    
    def __init__(self, parent=None, room: Optional[Room] = None):
        super().__init__(parent)
        self.setWindowTitle("Room Properties")
        self.setMinimumWidth(400)
        
        self.room = room
        self.setup_ui()
        
        if room:
            self.load_room(room)
            
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g., Living Room")
        layout.addRow("Room Name:", self.name_edit)
        
        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(2.0, 20.0)
        self.width_spin.setValue(5.0)
        self.width_spin.setSuffix(" m")
        layout.addRow("Width:", self.width_spin)
        
        self.depth_spin = QDoubleSpinBox()
        self.depth_spin.setRange(2.0, 20.0)
        self.depth_spin.setValue(4.0)
        self.depth_spin.setSuffix(" m")
        layout.addRow("Depth:", self.depth_spin)
        
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(2.0, 5.0)
        self.height_spin.setValue(3.0)
        self.height_spin.setSuffix(" m")
        layout.addRow("Height:", self.height_spin)
        
        self.x_spin = QDoubleSpinBox()
        self.x_spin.setRange(-50.0, 50.0)
        self.x_spin.setValue(0.0)
        self.x_spin.setSuffix(" m")
        layout.addRow("Position X:", self.x_spin)
        
        self.z_spin = QDoubleSpinBox()
        self.z_spin.setRange(-50.0, 50.0)
        self.z_spin.setValue(0.0)
        self.z_spin.setSuffix(" m")
        layout.addRow("Position Z:", self.z_spin)
        
        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        
    def load_room(self, room: Room):
        self.name_edit.setText(room.name)
        self.width_spin.setValue(room.width)
        self.depth_spin.setValue(room.depth)
        self.height_spin.setValue(room.height)
        self.x_spin.setValue(room.x)
        self.z_spin.setValue(room.z)
        
    def get_room_data(self) -> dict:
        return {
            'name': self.name_edit.text() or "Room",
            'width': self.width_spin.value(),
            'depth': self.depth_spin.value(),
            'height': self.height_spin.value(),
            'x': self.x_spin.value(),
            'z': self.z_spin.value()
        }


# ============================================================================
# Furniture Properties Dialog
# ============================================================================

class FurniturePropertiesDialog(QDialog):
    """Dialog for editing furniture properties."""
    
    def __init__(self, parent=None, furniture: Optional[Furniture] = None):
        super().__init__(parent)
        self.setWindowTitle("Furniture Properties")
        self.setMinimumWidth(400)
        
        self.furniture = furniture
        self.setup_ui()
        
        if furniture:
            self.load_furniture(furniture)
            
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.name_edit = QLineEdit()
        layout.addRow("Name:", self.name_edit)
        
        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(0.1, 10.0)
        self.width_spin.setValue(1.0)
        self.width_spin.setSingleStep(0.1)
        self.width_spin.setSuffix(" m")
        layout.addRow("Width:", self.width_spin)
        
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(0.1, 5.0)
        self.height_spin.setValue(1.0)
        self.height_spin.setSingleStep(0.1)
        self.height_spin.setSuffix(" m")
        layout.addRow("Height:", self.height_spin)
        
        self.depth_spin = QDoubleSpinBox()
        self.depth_spin.setRange(0.1, 10.0)
        self.depth_spin.setValue(1.0)
        self.depth_spin.setSingleStep(0.1)
        self.depth_spin.setSuffix(" m")
        layout.addRow("Depth:", self.depth_spin)
        
        # Rotation around Y axis
        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setValue(0.0)
        self.rotation_spin.setSingleStep(15.0)  # 15-degree increments
        self.rotation_spin.setWrapping(True)
        self.rotation_spin.setSuffix(" °")
        layout.addRow("Rotation:", self.rotation_spin)
        
        # Position
        self.x_spin = QDoubleSpinBox()
        self.x_spin.setRange(-100.0, 100.0)
        self.x_spin.setSingleStep(0.1)
        self.x_spin.setSuffix(" m")
        layout.addRow("Position X:", self.x_spin)
        
        self.y_spin = QDoubleSpinBox()
        self.y_spin.setRange(0.0, 10.0)
        self.y_spin.setSingleStep(0.1)
        self.y_spin.setSuffix(" m")
        layout.addRow("Position Y:", self.y_spin)
        
        self.z_spin = QDoubleSpinBox()
        self.z_spin.setRange(-100.0, 100.0)
        self.z_spin.setSingleStep(0.1)
        self.z_spin.setSuffix(" m")
        layout.addRow("Position Z:", self.z_spin)
        
        # Color button
        self.color_button = QPushButton()
        self.color_button.clicked.connect(self.choose_color)
        self.current_color = QColor(150, 100, 50)
        self.update_color_button()
        layout.addRow("Color:", self.color_button)
        
        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        
    def load_furniture(self, furniture: Furniture):
        self.name_edit.setText(furniture.name)
        self.width_spin.setValue(furniture.width)
        self.height_spin.setValue(furniture.height)
        self.depth_spin.setValue(furniture.depth)
        self.rotation_spin.setValue(furniture.rotation)
        self.x_spin.setValue(furniture.x)
        self.y_spin.setValue(furniture.y)
        self.z_spin.setValue(furniture.z)
        
        r, g, b = furniture.color
        self.current_color = QColor(int(r*255), int(g*255), int(b*255))
        self.update_color_button()
        
    def choose_color(self):
        color = QColorDialog.getColor(self.current_color, self, "Choose Furniture Color")
        if color.isValid():
            self.current_color = color
            self.update_color_button()
            
    def update_color_button(self):
        self.color_button.setStyleSheet(
            f"background-color: {self.current_color.name()}; "
            f"min-height: 25px; border: 1px solid #555;"
        )
        
    def get_furniture_data(self) -> dict:
        return {
            'name': self.name_edit.text() or "Furniture",
            'width': self.width_spin.value(),
            'height': self.height_spin.value(),
            'depth': self.depth_spin.value(),
            'rotation': self.rotation_spin.value(),
            'x': self.x_spin.value(),
            'y': self.y_spin.value(),
            'z': self.z_spin.value(),
            'color': (
                self.current_color.redF(),
                self.current_color.greenF(),
                self.current_color.blueF()
            )
        }


# ============================================================================
# Main Window
# ============================================================================

class HomeDesignerMainWindow(QMainWindow):
    """Main application window for Home Designer."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Home Designer - 3D Room Planner")
        self.setGeometry(100, 100, 1400, 900)
        
        self.next_room_id = 1
        self.setup_ui()
        self.connect_signals()
        
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Create splitter
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Left panel
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        
        # 3D View
        self.gl_widget = HomeDesignGLWidget()
        splitter.addWidget(self.gl_widget)
        
        # Set splitter sizes
        splitter.setSizes([300, 1100])
        
        # Status bar
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Welcome to Home Designer! Add rooms and furniture to get started.")
        
    def create_left_panel(self) -> QWidget:
        """Create the left control panel."""
        panel = QWidget()
        panel.setMaximumWidth(350)
        panel.setMinimumWidth(280)
        
        layout = QVBoxLayout(panel)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # Title
        title = QLabel("Home Designer")
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # ========== Rooms Section ==========
        room_group = QGroupBox("Rooms")
        room_layout = QVBoxLayout(room_group)
        
        self.room_list = QListWidget()
        self.room_list.setMinimumHeight(120)
        self.room_list.itemClicked.connect(self.on_room_selected)
        self.room_list.itemDoubleClicked.connect(self.edit_room)
        room_layout.addWidget(self.room_list)
        
        room_buttons = QHBoxLayout()
        
        self.add_room_btn = QPushButton("➕ Add Room")
        self.add_room_btn.clicked.connect(self.add_room)
        room_buttons.addWidget(self.add_room_btn)
        
        self.edit_room_btn = QPushButton("✏️ Edit")
        self.edit_room_btn.clicked.connect(self.edit_room)
        room_buttons.addWidget(self.edit_room_btn)
        
        self.delete_room_btn = QPushButton("🗑️ Delete")
        self.delete_room_btn.clicked.connect(self.delete_room)
        room_buttons.addWidget(self.delete_room_btn)
        
        room_layout.addLayout(room_buttons)
        layout.addWidget(room_group)
        
        # ========== Placed Furniture List ==========
        placed_group = QGroupBox("Placed Furniture")
        placed_layout = QVBoxLayout(placed_group)
        
        self.furniture_list = QListWidget()
        self.furniture_list.setMinimumHeight(100)
        self.furniture_list.itemClicked.connect(self.on_furniture_list_selected)
        self.furniture_list.itemDoubleClicked.connect(self.edit_selected_properties)
        placed_layout.addWidget(self.furniture_list)
        
        placed_buttons = QHBoxLayout()
        
        self.edit_furniture_btn = QPushButton("✏️ Edit")
        self.edit_furniture_btn.clicked.connect(self.edit_selected_properties)
        placed_buttons.addWidget(self.edit_furniture_btn)
        
        self.delete_furniture_btn = QPushButton("🗑️ Delete")
        self.delete_furniture_btn.clicked.connect(self.delete_selected)
        placed_buttons.addWidget(self.delete_furniture_btn)
        
        placed_layout.addLayout(placed_buttons)
        layout.addWidget(placed_group)
        
        # ========== Furniture Catalog ==========
        furniture_group = QGroupBox("Furniture Catalog")
        furniture_layout = QVBoxLayout(furniture_group)
        
        # Furniture buttons in a scrollable area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        furniture_widget = QWidget()
        furniture_buttons_layout = QVBoxLayout(furniture_widget)
        furniture_buttons_layout.setSpacing(5)
        
        # Furniture catalog items
        self.furniture_buttons = []
        for ftype in FurnitureType:
            btn = QPushButton(f"🪑 {ftype.value}")
            btn.setStyleSheet("""
                QPushButton {
                    text-align: left;
                    padding: 8px 15px;
                    background-color: #3a3a3a;
                    border: 1px solid #555;
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: #4a4a4a;
                    border-color: #777;
                }
            """)
            btn.clicked.connect(lambda checked, ft=ftype: self.start_placing(ft))
            furniture_buttons_layout.addWidget(btn)
            self.furniture_buttons.append((ftype, btn))
            
        scroll.setWidget(furniture_widget)
        furniture_layout.addWidget(scroll)
        
        # Instructions
        instructions = QLabel(
            "Click a furniture item above, then click inside a room to place it."
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("color: #aaa; font-size: 11px;")
        furniture_layout.addWidget(instructions)
        
        layout.addWidget(furniture_group)
        
        # ========== Selected Object Properties ==========
        props_group = QGroupBox("Selected Object")
        props_layout = QVBoxLayout(props_group)
        
        self.selected_label = QLabel("No selection")
        self.selected_label.setStyleSheet("color: #ccc; font-style: italic;")
        props_layout.addWidget(self.selected_label)
        
        self.edit_props_btn = QPushButton("✏️ Edit Properties")
        self.edit_props_btn.clicked.connect(self.edit_selected_properties)
        props_layout.addWidget(self.edit_props_btn)
        
        self.delete_selected_btn = QPushButton("🗑️ Delete Selected")
        self.delete_selected_btn.clicked.connect(self.delete_selected)
        props_layout.addWidget(self.delete_selected_btn)
        
        # Grouping buttons
        group_layout = QHBoxLayout()
        self.group_btn = QPushButton("🔗 Group")
        self.group_btn.clicked.connect(self.group_selected)
        group_layout.addWidget(self.group_btn)
        
        self.ungroup_btn = QPushButton("🔓 Ungroup")
        self.ungroup_btn.clicked.connect(self.ungroup_selected)
        group_layout.addWidget(self.ungroup_btn)
        
        props_layout.addLayout(group_layout)
        
        # Arrange furniture button (when room selected)
        self.arrange_btn = QPushButton("📐 Arrange Furniture in Room")
        self.arrange_btn.clicked.connect(self.arrange_selected_room)
        props_layout.addWidget(self.arrange_btn)
        
        layout.addWidget(props_group)
        
        # ========== Global Controls ==========
        global_group = QGroupBox("Global Controls")
        global_layout = QVBoxLayout(global_group)
        
        # Home scale
        scale_layout = QHBoxLayout()
        scale_layout.addWidget(QLabel("Home Scale:"))
        
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.5, 3.0)
        self.scale_spin.setValue(1.0)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.valueChanged.connect(self.on_scale_changed)
        scale_layout.addWidget(self.scale_spin)
        
        global_layout.addLayout(scale_layout)
        
        # Clear all button
        self.clear_btn = QPushButton("🗑️ Clear All")
        self.clear_btn.clicked.connect(self.clear_all)
        global_layout.addWidget(self.clear_btn)
        
        # Camera reset
        self.reset_cam_btn = QPushButton("📷 Reset Camera")
        self.reset_cam_btn.clicked.connect(self.reset_camera)
        global_layout.addWidget(self.reset_cam_btn)
        
        # Focus on selection
        self.focus_btn = QPushButton("🎯 Focus on Selection")
        self.focus_btn.clicked.connect(self.focus_on_selection)
        global_layout.addWidget(self.focus_btn)
        
        # Free Look toggle
        self.free_look_btn = QPushButton("🎮 Free Look Mode (F)")
        self.free_look_btn.setCheckable(True)
        self.free_look_btn.clicked.connect(self.toggle_free_look)
        global_layout.addWidget(self.free_look_btn)
        
        # Separator
        global_layout.addSpacing(10)
        
        # Export / Import
        self.export_btn = QPushButton("💾 Export Design (JSON)")
        self.export_btn.clicked.connect(self.export_design)
        global_layout.addWidget(self.export_btn)
        
        self.import_btn = QPushButton("📂 Import Design (JSON)")
        self.import_btn.clicked.connect(self.import_design)
        global_layout.addWidget(self.import_btn)
        
        layout.addWidget(global_group)
        
        layout.addStretch()
        
        return panel
        
    def connect_signals(self):
        """Connect signals from GL widget."""
        self.gl_widget.furniture_selected.connect(self.on_furniture_selected)
        self.gl_widget.room_selected.connect(self.on_room_selected_from_gl)
        
    def add_room(self):
        """Add a new room."""
        dialog = RoomDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            data = dialog.get_room_data()
            
            room = Room(
                id=self.next_room_id,
                name=data['name'],
                x=data['x'],
                z=data['z'],
                width=data['width'],
                depth=data['depth'],
                height=data['height']
            )
            self.next_room_id += 1
            
            self.gl_widget.add_room(room)
            self.update_room_list()
            
            self.status_bar.showMessage(f"Added room: {room.name}")
            
    def edit_room(self):
        """Edit selected room."""
        current = self.room_list.currentItem()
        if not current:
            QMessageBox.warning(self, "No Selection", "Please select a room to edit.")
            return
            
        room = current.data(Qt.UserRole)
        if not room:
            return
            
        dialog = RoomDialog(self, room)
        if dialog.exec_() == QDialog.Accepted:
            data = dialog.get_room_data()
            
            room.name = data['name']
            room.x = data['x']
            room.z = data['z']
            room.width = data['width']
            room.depth = data['depth']
            room.height = data['height']
            
            self.gl_widget.update()
            self.update_room_list()
            
            self.status_bar.showMessage(f"Updated room: {room.name}")
            
    def delete_room(self):
        """Delete selected room."""
        current = self.room_list.currentItem()
        if not current:
            QMessageBox.warning(self, "No Selection", "Please select a room to delete.")
            return
            
        room = current.data(Qt.UserRole)
        if not room:
            return
            
        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Delete room '{room.name}' and all its furniture?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.gl_widget.remove_room(room)
            self.update_room_list()
            self.update_furniture_list()
            self.status_bar.showMessage(f"Deleted room: {room.name}")
            
    def update_room_list(self):
        """Update the room list widget."""
        self.room_list.clear()
        for room in self.gl_widget.rooms:
            item = QListWidgetItem(f"📐 {room.name} ({room.width:.1f}×{room.depth:.1f}m)")
            item.setData(Qt.UserRole, room)
            self.room_list.addItem(item)
            
    def on_room_selected(self, item):
        """Handle room selection from list."""
        room = item.data(Qt.UserRole)
        if room:
            self.gl_widget.selected_room = room
            self.gl_widget.selected_furniture = None
            self.gl_widget.update()
            self.selected_label.setText(f"Room: {room.name}")
            
    def on_room_selected_from_gl(self, room):
        """Handle room selection from 3D view."""
        self.selected_label.setText(f"Room: {room.name}")
        # Select in list
        for i in range(self.room_list.count()):
            item = self.room_list.item(i)
            if item.data(Qt.UserRole) == room:
                self.room_list.setCurrentItem(item)
                break
                
    def on_furniture_selected(self, furniture):
        """Handle furniture selection."""
        self.selected_label.setText(f"Furniture: {furniture.name}")
        self.update_furniture_list()
        
    def on_furniture_list_selected(self, item):
        """Handle furniture selection from list."""
        furniture = item.data(Qt.UserRole)
        if furniture:
            self.gl_widget.selected_furniture = furniture
            self.gl_widget.selected_room = None
            self.gl_widget.update()
            self.selected_label.setText(f"Furniture: {furniture.name}")
            
    def update_furniture_list(self):
        """Update the placed furniture list widget."""
        self.furniture_list.clear()
        for furniture in self.gl_widget.furniture_items:
            room_name = "Unplaced"
            if furniture.room_id is not None:
                for room in self.gl_widget.rooms:
                    if room.id == furniture.room_id:
                        room_name = room.name
                        break
            item = QListWidgetItem(f"🪑 {furniture.name} ({room_name})")
            item.setData(Qt.UserRole, furniture)
            self.furniture_list.addItem(item)
        
    def start_placing(self, ftype: FurnitureType):
        """Start placing furniture of given type."""
        self.gl_widget.start_placing_furniture(ftype)
        self.status_bar.showMessage(f"Click inside a room to place {ftype.value}")
        
    def edit_selected_properties(self):
        """Edit properties of selected object."""
        if self.gl_widget.selected_furniture:
            furniture = self.gl_widget.selected_furniture
            dialog = FurniturePropertiesDialog(self, furniture)
            
            if dialog.exec_() == QDialog.Accepted:
                data = dialog.get_furniture_data()
                
                furniture.name = data['name']
                furniture.width = data['width']
                furniture.height = data['height']
                furniture.depth = data['depth']
                furniture.rotation = data['rotation']
                furniture.x = data['x']
                furniture.y = data['y']  # Use the user-specified Y value directly
                furniture.z = data['z']
                furniture.color = data['color']
                
                # NOTE: y is preserved as user set it. 
                # For floor-standing items, user should set y = height/2 manually,
                # or y=0 to auto-place at floor (handled at creation time only).
                
                self.gl_widget.update()
                self.update_furniture_list()
                self.status_bar.showMessage(f"Updated: {furniture.name}")
                
        elif self.gl_widget.selected_room:
            self.edit_room()
        else:
            QMessageBox.information(self, "No Selection", "Select a room or furniture item first.")
            
    def delete_selected(self):
        """Delete selected object."""
        if self.gl_widget.selected_furniture:
            furniture = self.gl_widget.selected_furniture
            reply = QMessageBox.question(
                self, "Confirm Delete",
                f"Delete '{furniture.name}'?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self.gl_widget.remove_furniture(furniture)
                self.selected_label.setText("No selection")
                self.update_furniture_list()
                self.status_bar.showMessage(f"Deleted: {furniture.name}")
                
        elif self.gl_widget.selected_room:
            self.delete_room()
        else:
            QMessageBox.information(self, "No Selection", "Select a room or furniture item first.")
            
    def group_selected(self):
        """Group selected furniture items together."""
        if not self.gl_widget.selected_furniture:
            QMessageBox.information(self, "No Selection", "Select a furniture item to group.")
            return
        self.gl_widget.group_selected()
        self.update_furniture_list()
        self.status_bar.showMessage("Items grouped together")
        
    def ungroup_selected(self):
        """Ungroup the selected furniture."""
        if not self.gl_widget.selected_furniture or self.gl_widget.selected_furniture.group_id is None:
            QMessageBox.information(self, "Not Grouped", "Selected item is not part of a group.")
            return
        self.gl_widget.ungroup_selected()
        self.update_furniture_list()
        self.status_bar.showMessage("Items ungrouped")
        
    def arrange_selected_room(self):
        """Auto-arrange furniture in the selected room along walls."""
        if self.gl_widget.selected_room:
            room = self.gl_widget.selected_room
            self.gl_widget.auto_arrange_room_walls(room)
            self.update_furniture_list()
            self.status_bar.showMessage(f"Arranged furniture in {room.name}")
        elif self.gl_widget.selected_furniture and self.gl_widget.selected_furniture.room_id is not None:
            # Find the room
            rid = self.gl_widget.selected_furniture.room_id
            for r in self.gl_widget.rooms:
                if r.id == rid:
                    self.gl_widget.auto_arrange_room_walls(r)
                    self.update_furniture_list()
                    self.status_bar.showMessage(f"Arranged furniture in {r.name}")
                    return
            QMessageBox.information(self, "No Room", "Selected furniture is not in any room.")
        else:
            QMessageBox.information(self, "No Room Selected", "Select a room first to arrange its furniture.")
            
    def on_scale_changed(self, scale: float):
        """Handle home scale change."""
        self.gl_widget.set_home_scale(scale)
        self.status_bar.showMessage(f"Home scale: {scale:.1f}x")
        
    def clear_all(self):
        """Clear everything."""
        reply = QMessageBox.question(
            self, "Clear All",
            "Clear all rooms and furniture?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.gl_widget.clear_all()
            self.update_room_list()
            self.update_furniture_list()
            self.selected_label.setText("No selection")
            self.status_bar.showMessage("All cleared")
            
    def reset_camera(self):
        """Reset camera to default position."""
        self.gl_widget.camera_distance = 15.0
        self.gl_widget.camera_rotation_x = 30.0
        self.gl_widget.camera_rotation_y = 45.0
        self.gl_widget.camera_target = [0.0, 0.0, 0.0]
        self.gl_widget.update()
        self.status_bar.showMessage("Camera reset")
        
    def focus_on_selection(self):
        """Center camera on the selected room or furniture."""
        if self.gl_widget.selected_furniture:
            f = self.gl_widget.selected_furniture
            self.gl_widget.camera_target = [f.x, f.y + f.height/2, f.z]
            self.gl_widget.camera_distance = max(f.width, f.depth) * 2 + 3
            self.gl_widget.update()
            self.status_bar.showMessage(f"Focused on: {f.name}")
        elif self.gl_widget.selected_room:
            r = self.gl_widget.selected_room
            self.gl_widget.camera_target = [r.x, r.height/2, r.z]
            self.gl_widget.camera_distance = max(r.width, r.depth) * 1.5 + 5
            self.gl_widget.update()
            self.status_bar.showMessage(f"Focused on: {r.name}")
        else:
            QMessageBox.information(self, "No Selection", "Select a room or furniture item to focus on.")
            
    def toggle_free_look(self):
        """Toggle free look mode (FPS-style WASD + mouse)."""
        enabled = self.free_look_btn.isChecked()
        self.gl_widget.set_free_look(enabled)
        # Button state already set by click, but sync if toggled by key
        if self.gl_widget.free_look_mode != enabled:
            self.free_look_btn.setChecked(self.gl_widget.free_look_mode)
    
    # ========================================================================
    # JSON Import / Export
    # ========================================================================
    
    def export_design(self):
        """Export the current home design to a JSON file."""
        if not self.gl_widget.rooms and not self.gl_widget.furniture_items:
            QMessageBox.warning(self, "Empty Design", "Nothing to export. Add some rooms and furniture first.")
            return
            
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Export Home Design", "home_design.json",
            "JSON Files (*.json);;All Files (*)"
        )
        if not filepath:
            return
            
        try:
            data = self._serialize_design()
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self.status_bar.showMessage(f"Exported to: {filepath}")
            QMessageBox.information(self, "Export Successful", f"Design saved to:\n{filepath}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export:\n{str(e)}")
            
    def import_design(self):
        """Import a home design from a JSON file."""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Import Home Design", "",
            "JSON Files (*.json);;All Files (*)"
        )
        if not filepath:
            return
            
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self._deserialize_design(data)
            self.status_bar.showMessage(f"Imported from: {filepath}")
            QMessageBox.information(self, "Import Successful", f"Design loaded from:\n{filepath}")
        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Failed to import:\n{str(e)}")
            
    def _serialize_design(self) -> Dict[str, Any]:
        """Convert current design to a serializable dictionary."""
        rooms_data = []
        for room in self.gl_widget.rooms:
            room_dict = {
                'id': room.id,
                'name': room.name,
                'x': room.x,
                'z': room.z,
                'width': room.width,
                'depth': room.depth,
                'height': room.height,
                'color': list(room.color),
                'wall_color': list(room.wall_color)
            }
            rooms_data.append(room_dict)
            
        furniture_data = []
        for f in self.gl_widget.furniture_items:
            furniture_dict = {
                'name': f.name,
                'type': f.furniture_type.value,  # Enum to string
                'x': f.x,
                'y': f.y,
                'z': f.z,
                'width': f.width,
                'height': f.height,
                'depth': f.depth,
                'color': list(f.color),
                'room_id': f.room_id
            }
            furniture_data.append(furniture_dict)
            
        return {
            'version': 1,
            'rooms': rooms_data,
            'furniture': furniture_data,
            'camera': {
                'distance': self.gl_widget.camera_distance,
                'rotation_x': self.gl_widget.camera_rotation_x,
                'rotation_y': self.gl_widget.camera_rotation_y,
                'target': list(self.gl_widget.camera_target)
            }
        }
        
    def _deserialize_design(self, data: Dict[str, Any]):
        """Load design from a dictionary."""
        # Clear existing
        self.gl_widget.clear_all()
        
        # Restore rooms
        max_id = 0
        for rd in data.get('rooms', []):
            room = Room(
                id=rd['id'],
                name=rd['name'],
                x=rd['x'],
                z=rd['z'],
                width=rd['width'],
                depth=rd['depth'],
                height=rd.get('height', 3.0),
                color=tuple(rd.get('color', (0.9, 0.9, 0.85))),
                wall_color=tuple(rd.get('wall_color', (0.95, 0.95, 0.92)))
            )
            self.gl_widget.rooms.append(room)
            max_id = max(max_id, room.id)
        self.next_room_id = max_id + 1
        
        # Build a lookup for rooms by id
        room_by_id = {r.id: r for r in self.gl_widget.rooms}
        
        # Restore furniture
        for fd in data.get('furniture', []):
            try:
                ftype = FurnitureType(fd['type'])
            except ValueError:
                ftype = FurnitureType.SOFA  # fallback
                
            furniture = Furniture(
                name=fd['name'],
                furniture_type=ftype,
                x=fd['x'],
                y=fd['y'],
                z=fd['z'],
                width=fd['width'],
                height=fd['height'],
                depth=fd['depth'],
                color=tuple(fd.get('color', (0.6, 0.4, 0.2))),
                room_id=fd.get('room_id')
            )
            self.gl_widget.furniture_items.append(furniture)
            
            # Also add to room's furniture list if room exists
            if furniture.room_id and furniture.room_id in room_by_id:
                room_by_id[furniture.room_id].furniture.append(furniture)
                
        # Restore camera if present
        cam = data.get('camera', {})
        if cam:
            self.gl_widget.camera_distance = cam.get('distance', 15.0)
            self.gl_widget.camera_rotation_x = cam.get('rotation_x', 30.0)
            self.gl_widget.camera_rotation_y = cam.get('rotation_y', 45.0)
            self.gl_widget.camera_target = cam.get('target', [0.0, 0.0, 0.0])
            
        # Refresh UI
        self.gl_widget.update()
        self.update_room_list()
        self.update_furniture_list()
        self.selected_label.setText("No selection")


def main():
    """Main entry point."""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Set dark theme
    palette = app.palette()
    palette.setColor(palette.Window, QColor(40, 40, 40))
    palette.setColor(palette.WindowText, QColor(220, 220, 220))
    palette.setColor(palette.Base, QColor(30, 30, 30))
    palette.setColor(palette.AlternateBase, QColor(45, 45, 45))
    palette.setColor(palette.ToolTipBase, QColor(220, 220, 220))
    palette.setColor(palette.ToolTipText, QColor(220, 220, 220))
    palette.setColor(palette.Text, QColor(220, 220, 220))
    palette.setColor(palette.Button, QColor(50, 50, 50))
    palette.setColor(palette.ButtonText, QColor(220, 220, 220))
    palette.setColor(palette.BrightText, QColor(255, 0, 0))
    palette.setColor(palette.Highlight, QColor(70, 120, 200))
    palette.setColor(palette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)
    
    window = HomeDesignerMainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
