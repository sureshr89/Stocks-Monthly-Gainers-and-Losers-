import unittest
from datetime import date

from trader_mindset import TRADER_MINDSET_MESSAGES, get_daily_trader_mindset


class DailyTraderMindsetTests(unittest.TestCase):
    def test_same_date_always_returns_same_reminder(self):
        day = date(2026, 12, 30)
        self.assertEqual(get_daily_trader_mindset(day), get_daily_trader_mindset(day))

    def test_consecutive_dates_rotate_to_a_different_reminder(self):
        first = date(2026, 12, 30)
        self.assertNotEqual(get_daily_trader_mindset(first), get_daily_trader_mindset(date(2026, 12, 31)))

    def test_full_cycle_covers_every_message_once(self):
        start = date(2026, 12, 30).toordinal()
        selected = [get_daily_trader_mindset(date.fromordinal(start + offset))
                    for offset in range(len(TRADER_MINDSET_MESSAGES))]
        self.assertEqual(len(set(selected)), len(TRADER_MINDSET_MESSAGES))
        self.assertEqual(set(selected), set(TRADER_MINDSET_MESSAGES))

    def test_each_message_has_title_message_and_practical_action(self):
        for title, message, practice in TRADER_MINDSET_MESSAGES:
            with self.subTest(title=title):
                self.assertTrue(title.strip())
                self.assertTrue(message.strip())
                self.assertTrue(practice.strip())


if __name__ == "__main__":
    unittest.main()
