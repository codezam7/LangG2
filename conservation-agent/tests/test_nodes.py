import unittest
from agents.nodes import agent_node
from agents.state import AgentState

class TestNodes(unittest.TestCase):
    def test_agent_node(self):
        state = {"messages": []}
        result = agent_node(state)
        self.assertIn("messages", result)
        self.assertEqual(result["messages"][0], "Agent decision made")

if __name__ == '__main__':
    unittest.main()
