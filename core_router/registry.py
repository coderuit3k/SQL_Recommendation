from dataclasses import dataclass
from typing import Dict, Optional, List

@dataclass
class RouteSpec:
    route_id: str
    intent: str
    description: str
    target_flow: str

# Router registry
class RouterRegistry:
    """Registry of available high-level routes."""

    def __init__(self) -> None:
        """
        Initialize the router registry.
        Returns:
            None
        """
        
        self._routes: Dict[str, RouteSpec] = {
            "search_recommendation": RouteSpec(
                route_id="search_recommendation",
                intent="SEARCH",
                description="Text-to-SQL + retrieval + ranking + explanation",
                target_flow="search_flow",
            ),
            "analytic_sql": RouteSpec(
                route_id="analytic_sql",
                intent="ANALYTIC",
                description="Text-to-SQL analytics answer flow",
                target_flow="analytic_flow",
            ),
        }

    # Get route by route_id
    def get(self, route_id: str) -> Optional[RouteSpec]:
        return self._routes.get(route_id)

    # Get route by intent
    def get_by_intent(self, intent: str) -> Optional[RouteSpec]:
        for route in self._routes.values():
            if route.intent == intent:
                return route
        return None

    # List all routes
    def list_routes(self) -> List[RouteSpec]:
        return list(self._routes.values())
