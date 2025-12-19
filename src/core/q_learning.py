import random
from typing import Dict, Tuple, List
from .maze import Maze, Cell
from ..config.constants import (
    ACTION_DELTAS, REWARD_GOAL, REWARD_WALL_HIT, REWARD_STEP,
    REWARD_KEY, REWARD_DOOR_UNLOCK, REWARD_THINKING
)


class QLearningAgent:
    """Q-learning agent for solving mazes with keys and doors."""

    def __init__(self, maze: Maze, learning_rate: float = 0.1,
                 discount_factor: float = 0.95, epsilon: float = 0.1,
                 vision_range: int = 3):
        """
        Initialize Q-learning agent.

        Args:
            maze: The maze environment
            learning_rate: Learning rate (alpha)
            discount_factor: Discount factor for future rewards (gamma)
            epsilon: Exploration rate (epsilon-greedy)
            vision_range: How many cells ahead the agent can see
        """
        self.maze = maze
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.vision_range = vision_range

        # Q-table: state -> action -> Q-value
        # State is now (vision_hash, has_key) for better planning
        # Falls back to (x, y, has_key) if vision not used
        self.q_table: Dict[Tuple, Dict[int, float]] = {}
        self.use_vision = vision_range > 0
        self.actions = list(range(len(ACTION_DELTAS)))
        self.action_deltas = ACTION_DELTAS

        # Statistics
        self.episodes = 0
        self.total_steps = 0
        self.successful_episodes = 0

        # Thinking tracking
        self.thinking_count = 0  # Count of thinking actions in current episode
        self.total_thinking_count = 0  # Total thinking across all episodes

    def get_state_representation(self, pos: Tuple[int, int], has_key: int) -> Tuple:
        """
        Get state representation (with or without vision).

        Args:
            pos: Position (x, y)
            has_key: Whether agent has key (0 or 1)

        Returns:
            State tuple for Q-table lookup
        """
        if self.use_vision:
            vision_hash = self.maze.get_vision_hash(pos, self.vision_range, bool(has_key))
            return (vision_hash, has_key)
        else:
            return (pos[0], pos[1], has_key)

    def get_q_value(self, state: Tuple, action: int) -> float:
        """Get Q-value for state-action pair."""
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in self.actions}
        return self.q_table[state].get(action, 0.0)

    def set_q_value(self, state: Tuple, action: int, value: float):
        """Set Q-value for state-action pair."""
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in self.actions}
        self.q_table[state][action] = value

    def choose_action(self, pos: Tuple[int, int], has_key: int, training: bool = True) -> int:
        """
        Choose action using epsilon-greedy policy.

        Args:
            pos: Current position (x, y)
            has_key: Whether agent has key (0 or 1)
            training: If False, always use greedy policy
        """
        state = self.get_state_representation(pos, has_key)

        if training and random.random() < self.epsilon:
            # Exploration: random action
            valid_actions = self._get_valid_actions(pos, has_key)
            return random.choice(valid_actions) if valid_actions else 0

        # Exploitation: choose best action
        return self._get_best_action(pos, has_key)

    def _get_valid_actions(self, pos: Tuple[int, int], has_key: int) -> List[int]:
        """Get list of valid actions from current position."""
        x, y = pos
        valid = []
        for action in self.actions:
            dx, dy = self.action_deltas[action]
            new_pos = (x + dx, y + dy)
            if self.maze.is_valid_position(new_pos, has_key=bool(has_key)):
                valid.append(action)
        return valid if valid else [0]  # Last resort: default to action 0

    def _get_best_action(self, pos: Tuple[int, int], has_key: int) -> int:
        """Get the best action (highest Q-value) from current position."""
        state = self.get_state_representation(pos, has_key)
        valid_actions = self._get_valid_actions(pos, has_key)
        if not valid_actions:
            return 0

        best_action = valid_actions[0]
        best_q = self.get_q_value(state, best_action)

        for action in valid_actions:
            q_value = self.get_q_value(state, action)
            if q_value > best_q:
                best_q = q_value
                best_action = action

        return best_action

    def get_action_q_values(self, pos: Tuple[int, int], has_key: int) -> Dict[int, float]:
        """
        Get Q-values for all actions from current position.

        Args:
            pos: Current position (x, y)
            has_key: Whether agent has key (0 or 1)

        Returns:
            Dictionary mapping action -> Q-value
        """
        state = self.get_state_representation(pos, has_key)
        valid_actions = self._get_valid_actions(pos, has_key)
        return {action: self.get_q_value(state, action) for action in valid_actions}

    def get_best_action_info(self, pos: Tuple[int, int], has_key: int) -> Tuple[int, float, Dict[int, float]]:
        """
        Get information about the best action and all action Q-values.

        Returns:
            (best_action, best_q_value, all_q_values)
        """
        all_q_values = self.get_action_q_values(pos, has_key)
        if not all_q_values:
            return (0, 0.0, {})

        best_action = max(all_q_values, key=all_q_values.get)
        best_q = all_q_values[best_action]

        return (best_action, best_q, all_q_values)

    def should_think(self, pos: Tuple[int, int], has_key: int,
                    uncertainty_threshold: float = 0.5,
                    q_value_variance_threshold: float = 2.0,
                    max_thinking_per_episode: int = 10) -> bool:
        """
        Determine if the agent should think/plan based on its current state.
        Considers the cost of thinking (penalty) and limits excessive thinking.

        Args:
            pos: Current position (x, y)
            has_key: Whether agent has key (0 or 1)
            uncertainty_threshold: Threshold for uncertainty (lower = more likely to think)
            q_value_variance_threshold: If Q-values are too similar, think more
            max_thinking_per_episode: Maximum thinking actions per episode

        Returns:
            True if agent should think, False otherwise
        """
        # Don't think if we've already thought too much this episode
        if self.thinking_count >= max_thinking_per_episode:
            return False

        all_q_values = self.get_action_q_values(pos, has_key)
        if not all_q_values or len(all_q_values) < 2:
            return False

        q_values = list(all_q_values.values())
        q_stats = self._calculate_q_statistics(q_values)

        # Calculate thinking cost (escalating penalty for more thinking)
        thinking_cost = abs(REWARD_THINKING) * (1 + self.thinking_count * 0.1)

        # Determine if thinking is beneficial
        should_think = self._should_think_based_on_uncertainty(
            q_stats,
            uncertainty_threshold,
            q_value_variance_threshold,
            thinking_cost
        )

        return should_think

    def _calculate_q_statistics(self, q_values: List[float]) -> Dict[str, float]:
        """Calculate Q-value statistics for uncertainty detection."""
        from utils import calculate_q_value_statistics
        stats = calculate_q_value_statistics(q_values)

        # Add second best for tie detection
        if len(q_values) > 1:
            sorted_q = sorted(q_values, reverse=True)
            stats['second_best'] = sorted_q[1]
            stats['difference'] = stats['max'] - stats['second_best']
        else:
            stats['second_best'] = stats['max']
            stats['difference'] = 0.0

        return stats

    def _should_think_based_on_uncertainty(self, q_stats: Dict[str, float],
                                          uncertainty_threshold: float,
                                          variance_threshold: float,
                                          thinking_cost: float) -> bool:
        """Determine if thinking is beneficial based on uncertainty metrics."""
        # Check uncertainty conditions
        low_variance = q_stats['variance'] < variance_threshold
        close_values = q_stats['difference'] < uncertainty_threshold
        exploring = q_stats['max'] < -thinking_cost

        uncertainty_benefit = low_variance or close_values or exploring

        # Only think if benefit outweighs cost
        worth_thinking = (
            abs(q_stats['max']) > thinking_cost or
            q_stats['variance'] < 1.0
        )

        return uncertainty_benefit and worth_thinking

    def record_thinking(self):
        """Record that the agent is thinking (for penalty calculation)."""
        self.thinking_count += 1
        self.total_thinking_count += 1

    def reset_thinking_count(self):
        """Reset thinking count for new episode."""
        self.thinking_count = 0

    def get_reward(self, pos: Tuple[int, int], has_key: int,
                   next_pos: Tuple[int, int], next_has_key: int) -> float:
        """
        Calculate reward for transitioning from position to next position.

        Args:
            pos: Current position (x, y)
            has_key: Whether agent has key (0 or 1)
            next_pos: Next position (x, y)
            next_has_key: Whether agent has key after move (0 or 1)
        """
        x, y = pos
        nx, ny = next_pos

        # Goal reached
        if self.maze.is_goal(next_pos):
            return REWARD_GOAL

        # Key collected
        if not has_key and next_has_key:
            return REWARD_KEY

        # Door unlocked (passed through door with key)
        if self.maze.is_door_position((x, y)) and has_key and self.maze.is_door_position(next_pos):
            return REWARD_DOOR_UNLOCK

        # Hit wall or door without key
        if (x, y) == (nx, ny):
            return REWARD_WALL_HIT

        # Normal step
        return REWARD_STEP

    def update_q_value(self, pos: Tuple[int, int], has_key: int, action: int,
                      reward: float, next_pos: Tuple[int, int], next_has_key: int):
        """Update Q-value using Q-learning formula."""
        state = self.get_state_representation(pos, has_key)
        next_state = self.get_state_representation(next_pos, next_has_key)

        current_q = self.get_q_value(state, action)

        # Get max Q-value for next state
        next_valid_actions = self._get_valid_actions(next_pos, next_has_key)
        if next_valid_actions:
            max_next_q = max(self.get_q_value(next_state, a) for a in next_valid_actions)
        else:
            max_next_q = 0.0

        # Q-learning update: Q(s,a) = Q(s,a) + α[r + γ*max(Q(s',a')) - Q(s,a)]
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )

        self.set_q_value(state, action, new_q)

    def train_episode(self, max_steps: int = 1000) -> Tuple[bool, int, List[Tuple[int, int]]]:
        """
        Train for one episode.

        Returns:
            (success, steps, path)
        """
        # Reset thinking count for new episode
        self.reset_thinking_count()

        x, y = self.maze.start_pos
        has_key = 0
        path = [(x, y)]
        steps = 0

        while steps < max_steps:
            pos = (x, y)
            action = self.choose_action(pos, has_key, training=True)

            # Execute action and get next state
            next_pos, next_has_key = self._execute_action(pos, has_key, action)

            # Learn from transition
            reward = self.get_reward(pos, has_key, next_pos, next_has_key)
            self.update_q_value(pos, has_key, action, reward, next_pos, next_has_key)

            # Update state
            x, y = next_pos[0], next_pos[1]
            has_key = next_has_key
            path.append((x, y))
            steps += 1

            if self.maze.is_goal((x, y)):
                self.successful_episodes += 1
                return True, steps, path

        # Apply final thinking penalty at end of episode (cumulative cost)
        if self.thinking_count > 0:
            # Escalating penalty for excessive thinking
            total_penalty = REWARD_THINKING * self.thinking_count * (1 + self.thinking_count * 0.05)
            # Apply penalty to last state to discourage thinking
            if path:
                last_pos = path[-1]
                last_state = self.get_state_representation(last_pos, has_key)
                # Reduce Q-value of last state to reflect thinking cost
                for action in self.actions:
                    current_q = self.get_q_value(last_state, action)
                    self.set_q_value(last_state, action, current_q + total_penalty / len(self.actions))

        return False, steps, path

    def _execute_action(self, pos: Tuple[int, int], has_key: int, action: int) -> Tuple[Tuple[int, int], int]:
        """
        Execute an action and return the resulting position and key status.

        Returns:
            (next_position, next_has_key)
        """
        dx, dy = self.action_deltas[action]
        next_pos = (pos[0] + dx, pos[1] + dy)

        # Check if position is valid (considering key for door)
        if not self.maze.is_valid_position(next_pos, has_key=bool(has_key)):
            # Hit wall or door without key - stay in place
            return pos, has_key

        # Check if we collected the key
        next_has_key = has_key
        if self.maze.is_key_position(next_pos):
            next_has_key = 1

        return next_pos, next_has_key

        # Apply final thinking penalty at end of episode (cumulative cost)
        if self.thinking_count > 0:
            from constants import REWARD_THINKING
            # Escalating penalty for excessive thinking
            total_penalty = REWARD_THINKING * self.thinking_count * (1 + self.thinking_count * 0.05)
            # Apply penalty to last state to discourage thinking
            if path:
                last_pos = path[-1]
                last_state = self.get_state_representation(last_pos, has_key)
                # Reduce Q-value of last state to reflect thinking cost
                for action in self.actions:
                    current_q = self.get_q_value(last_state, action)
                    self.set_q_value(last_state, action, current_q + total_penalty / len(self.actions))

        return False, steps, path

    def solve(self, max_steps: int = 1000) -> Tuple[bool, int, List[Tuple[int, int]]]:
        """
        Solve the maze using learned Q-values (no exploration).

        Returns:
            (success, steps, path)
        """
        x, y = self.maze.start_pos
        has_key = 0
        path = [(x, y)]
        steps = 0
        visited = set()

        while steps < max_steps:
            pos = (x, y)
            state = self.get_state_representation(pos, has_key)

            if state in visited:
                # Stuck in loop
                break
            visited.add(state)

            action = self.choose_action(pos, has_key, training=False)

            # Execute action
            next_pos, next_has_key = self._execute_action(pos, has_key, action)

            # Check if we're stuck (couldn't move)
            if next_pos == pos and has_key == next_has_key:
                break

            x, y = next_pos
            has_key = next_has_key
            path.append((x, y))
            steps += 1

            if self.maze.is_goal((x, y)):
                return True, steps, path

        return False, steps, path
