"""SonicAI EQ widget sub-package."""
from .spectrum   import SpectrumWidget
from .eq_widget  import EQPanel
from .sidebar    import SidebarWidget

__all__ = ["SpectrumWidget", "EQPanel", "SidebarWidget"]

from .training_panel import TrainingPanel