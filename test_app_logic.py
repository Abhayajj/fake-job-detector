# test_app_logic.py
import unittest
import os
import datetime
import numpy as np

class TestFakeJobDetectorLogic(unittest.TestCase):
    
    def setUp(self):
        from app import (
            clean_text, has_scam_keyword, check_domain_alignment,
            verify_email_domain, predict_text, chatbot_answer,
            get_domain_age_days, verify_ssl_veracity,
            check_domain_reputation, flag_listing, check_blacklist_status,
            extract_text_from_pdf
        )
        self.clean_text = clean_text
        self.has_scam_keyword = has_scam_keyword
        self.check_domain_alignment = check_domain_alignment
        self.verify_email_domain = verify_email_domain
        self.predict_text = predict_text
        self.chatbot_answer = chatbot_answer
        self.get_domain_age_days = get_domain_age_days
        self.verify_ssl_veracity = verify_ssl_veracity
        self.check_domain_reputation = check_domain_reputation
        self.flag_listing = flag_listing
        self.check_blacklist_status = check_blacklist_status
        self.extract_text_from_pdf = extract_text_from_pdf

    def test_clean_text(self):
        txt = "Click here http://example.com/job to apply now! 123 USD"
        cleaned = self.clean_text(txt)
        self.assertNotIn("http", cleaned)
        self.assertNotIn("123", cleaned)
        self.assertEqual(cleaned, "click here to apply now usd")

    def test_has_scam_keyword(self):
        text_with_scam = "you must pay a registration fee for this job."
        text_safe = "please submit your resume for consideration."
        self.assertEqual(self.has_scam_keyword(text_with_scam), 1)
        self.assertEqual(self.has_scam_keyword(text_safe), 0)

    def test_check_domain_alignment(self):
        res1 = self.check_domain_alignment("hr-department@gmail.com", "Google")
        self.assertFalse(res1["aligned"])
        self.assertTrue(res1["free"])
        
        res2 = self.check_domain_alignment("careers@infosys.com", "Infosys")
        self.assertTrue(res2["aligned"])
        self.assertFalse(res2["free"])

    def test_verify_email_domain(self):
        res_free = self.verify_email_domain("test@yahoo.com")
        self.assertTrue(res_free["free_domain"])
        
        res_custom = self.verify_email_domain("contact@google.com")
        self.assertFalse(res_custom["free_domain"])

    def test_predict_text(self):
        txt_real = "We are hiring a front-end developer skilled in React and CSS for our Gurgaon office."
        pred_real = self.predict_text(txt_real)
        self.assertIn("prediction", pred_real)
        self.assertIn("prob_fake", pred_real)

    def test_chatbot_answer(self):
        ans = self.chatbot_answer("Is this job real?")
        self.assertIsNotNone(ans)
        self.assertTrue(len(ans) > 0)

    # --- New Tests for Advanced Features ---
    
    def test_get_domain_age_days(self):
        # Established domain (google.com) should have age in days > 365
        days, date_str = self.get_domain_age_days("recruitment@google.com")
        if days is not None:
            self.assertTrue(days > 365)
            self.assertIsNotNone(date_str)
        else:
            # If rate-limited or offline, verify it returns error status
            self.assertIn("failed", date_str.lower())
            
        # Free domain should return None with free domain message
        days_free, msg = self.get_domain_age_days("scammer@gmail.com")
        self.assertIsNone(days_free)
        self.assertIn("public", msg.lower())

    def test_verify_ssl_veracity(self):
        # Secure website (https://github.com)
        res = self.verify_ssl_veracity("https://github.com")
        # Since we may run without network, handle socket errors gracefully
        if "failed" not in res["details"].lower():
            self.assertTrue(res["valid"])
            self.assertIsNotNone(res["expiry"])
            
        # Invalid format
        res_invalid = self.verify_ssl_veracity("invalid_url")
        self.assertFalse(res_invalid["valid"])

    def test_check_domain_reputation(self):
        # Whitelisted corporate domain
        res_white = self.check_domain_reputation("hr@microsoft.com")
        self.assertEqual(res_white["status"], "Safe")
        self.assertTrue(res_white["score"] > 90)
        
        # Free email
        res_free = self.check_domain_reputation("hr@gmail.com")
        self.assertEqual(res_free["status"], "Warning")
        self.assertTrue(res_free["score"] < 40)

    def test_community_blacklist(self):
        test_target = "test-scam-url.net"
        initial_reports = self.check_blacklist_status(test_target)
        
        # Flag the listing
        flag_success = self.flag_listing(test_target)
        self.assertTrue(flag_success)
        
        # Verify count increased
        new_reports = self.check_blacklist_status(test_target)
        self.assertEqual(new_reports, initial_reports + 1)

    def test_extract_text_from_pdf(self):
        # We can extract text from empty bytes, it should raise error or return empty
        res = self.extract_text_from_pdf(b"")
        self.assertIn("error", res.lower())

if __name__ == '__main__':
    unittest.main()
