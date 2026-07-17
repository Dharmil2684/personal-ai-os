"""
bot/router.py — Channel-to-Agent routing.

WHY THIS EXISTS:
    Each Discord channel is "owned" by one agent.
    When a message arrives, the router answers: "which agent should handle this?"

    This is a simple lookup table for now. In a future day, this could become
    smarter — using intent classification to route even within a general channel.

DESIGN:
    Channel name → AgentName (our internal enum)

    Multiple channels can map to the same agent:
    - #coding AND #review AND #architecture → Edward (CODING)
    - #learning AND #revision → Korosensei (LEARNING)
    - #papers AND #github AND #benchmarks → Senku (RESEARCH)

    Channels NOT in this map (e.g. #general, #ideas) will only get a response
    if the bot is @mentioned — Shikamaru handles those by default.
"""

from core.types import AgentName


# Channel name → Agent mapping.
# Keys are lowercase Discord channel names (without the # symbol).
CHANNEL_AGENT_MAP: dict[str, AgentName] = {
    # Planner channels → Shikamaru
    "planner": AgentName.PLANNER,

    # Learning channels → Korosensei
    "learning": AgentName.LEARNING,
    "revision": AgentName.LEARNING,

    # Coding channels → Edward
    "coding": AgentName.CODING,
    "review": AgentName.CODING,
    "architecture": AgentName.CODING,

    # Research channels → Senku
    "papers": AgentName.RESEARCH,
    "github": AgentName.RESEARCH,
    "benchmarks": AgentName.RESEARCH,

    # News channel → Morgans
    "ai-news": AgentName.NEWS,

    # Journal / ideas → Robin
    "journal": AgentName.MEMORY,
    "ideas": AgentName.MEMORY,
}

# Default agent for @mentions outside designated channels.
# Shikamaru is the orchestrator — he receives everything he doesn't recognise
# and either answers or routes to the right agent.
DEFAULT_AGENT = AgentName.PLANNER


def get_agent_for_channel(channel_name: str) -> AgentName | None:
    """
    Return the agent responsible for a Discord channel, or None if unassigned.

    Args:
        channel_name: The Discord channel name (without #), e.g. "coding"

    Returns:
        AgentName if the channel has an assigned agent, None otherwise.

    Usage:
        agent = get_agent_for_channel(message.channel.name)
        if agent is None:
            # Only respond if @mentioned
            ...
    """
    return CHANNEL_AGENT_MAP.get(channel_name.lower())


def get_agent_for_mention(channel_name: str) -> AgentName:
    """
    Return the agent to use when the bot is @mentioned.

    If in an agent channel, use that channel's agent.
    Otherwise, default to Shikamaru (orchestrator).

    Args:
        channel_name: The Discord channel name (without #)

    Returns:
        AgentName — never None (always falls back to DEFAULT_AGENT)
    """
    return CHANNEL_AGENT_MAP.get(channel_name.lower(), DEFAULT_AGENT)


def get_channel_for_agent(agent: AgentName) -> list[str]:
    """
    Return all channels owned by a given agent.

    Useful for displaying routing info in !status command.
    """
    return [ch for ch, a in CHANNEL_AGENT_MAP.items() if a == agent]
