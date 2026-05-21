import logging
import os
from typing import Optional
from dotenv import load_dotenv
from supabase import Client, create_client

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Supabase client factory
class SupabaseClientFactory:
    """Factory for creating Supabase clients from environment variables."""

    @staticmethod
    def create() -> Optional[Client]:
        """
        Create a Supabase client from environment variables.
        Returns:
            Optional[Client] - The Supabase client
        """
        
        url = os.getenv("SUPABASE_URL")
        key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

        if not url or not key:
            logger.warning("[Supabase] Missing SUPABASE_URL or key. Persistence disabled.")
            return None

        try:
            client = create_client(url, key)
            logger.info("[Supabase] Client initialized.")
            return client
        except Exception:
            logger.exception("[Supabase] Client initialization failed.")
            return None