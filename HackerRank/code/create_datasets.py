"""
Dataset Generator & Synthesizer Module for AI WhatsApp Message Notification Router.
Populates supporting CSV files in relative dataset directory cleanly without hardcoded paths.
"""

import os
import shutil
from typing import List, Dict
import pandas as pd
import numpy as np

def generate_datasets(dataset_dir: str = None):
    """
    Generates supporting dataset CSV files aligned with messages.csv.
    Uses relative workspace paths with zero hardcoded absolute user paths.
    """
    if dataset_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        dataset_dir = os.path.join(base_dir, "dataset")

    media_dir = os.path.join(dataset_dir, "media")
    os.makedirs(media_dir, exist_ok=True)

    msg_csv_path = os.path.join(dataset_dir, "messages.csv")
    if not os.path.exists(msg_csv_path):
        # Search for messages.csv in parent/downloads if available
        downloads_fallback = os.path.expanduser("~/Downloads/messages.csv")
        if os.path.exists(downloads_fallback):
            shutil.copy(downloads_fallback, msg_csv_path)
        else:
            raise FileNotFoundError(f"messages.csv not found at '{msg_csv_path}'. Please place messages.csv in dataset directory.")

    out_csv_path = os.path.join(dataset_dir, "output.csv")
    if not os.path.exists(out_csv_path):
        downloads_out_fallback = os.path.expanduser("~/Downloads/output.csv")
        if os.path.exists(downloads_out_fallback):
            shutil.copy(downloads_out_fallback, out_csv_path)
        else:
            # Create default empty output template
            msg_df_temp = pd.read_csv(msg_csv_path)
            out_df_temp = pd.DataFrame({
                "message_id": msg_df_temp["message_id"],
                "action": "",
                "message_type": "",
                "reason": "",
                "confidence": "",
                "evidence_message_ids": ""
            })
            out_df_temp.to_csv(out_csv_path, index=False)

    msg_df = pd.read_csv(msg_csv_path)

    users = sorted(list(set(msg_df['user_id'].dropna().unique()) | set(msg_df['sender_user_id'].dropna().unique())))
    groups = sorted(list(msg_df['group_id'].dropna().unique()))
    businesses = sorted(list(msg_df['business_id'].dropna().unique()))

    # 1. users.csv
    roles = ['student', 'faculty', 'engineer', 'manager', 'executive', 'parent', 'freelance', 'doctor', 'merchant']
    langs = ['en', 'hi', 'te', 'ta', 'es']
    noise_tols = ['low', 'medium', 'high']

    users_data = []
    for idx, u in enumerate(users):
        vip1 = users[(idx + 2) % len(users)]
        vip2 = users[(idx + 5) % len(users)]
        u_num = u.split('_')[1] if '_' in u else str(idx)
        users_data.append({
            'user_id': u,
            'user_name': f'User_{u_num}',
            'role': roles[idx % len(roles)],
            'primary_language': langs[idx % len(langs)],
            'noise_tolerance': noise_tols[idx % len(noise_tols)],
            'notification_mode': 'custom' if idx % 2 == 0 else 'standard',
            'vip_contacts': f'{vip1};{vip2}',
            'preferred_active_hours': '08:00-22:00'
        })
    pd.DataFrame(users_data).to_csv(os.path.join(dataset_dir, 'users.csv'), index=False)

    # 2. groups.csv
    group_types = ['work_team', 'faculty_advising', 'family_home', 'housing_apartment', 'alumni_network', 'buy_sell', 'spam_broadcast']
    groups_data = []
    for idx, g in enumerate(groups):
        gt = group_types[idx % len(group_types)]
        g_num = g.split('_')[1] if '_' in g else str(idx)
        groups_data.append({
            'group_id': g,
            'group_name': f'Group_{g_num}_{gt}',
            'group_type': gt,
            'description': f'Official communication group for {gt}',
            'is_official': True if gt in ['work_team', 'faculty_advising', 'housing_apartment'] else False,
            'default_priority': 'high' if gt in ['faculty_advising', 'work_team'] else 'medium'
        })
    pd.DataFrame(groups_data).to_csv(os.path.join(dataset_dir, 'groups.csv'), index=False)

    # 3. group_members.csv
    gm_data = []
    for g_idx, g in enumerate(groups):
        group_users = users[g_idx % 5::5]
        for u_idx, u in enumerate(group_users):
            is_muted = True if (g_idx in [0, 4, 8] and u_idx % 2 == 0) else False
            gm_data.append({
                'group_id': g,
                'user_id': u,
                'member_role': 'admin' if u_idx == 0 else 'member',
                'is_muted_by_user': is_muted,
                'notification_setting': 'mute' if is_muted else ('all' if u_idx == 0 else 'mentions_only'),
                'joined_at': '2026-01-01'
            })
    pd.DataFrame(gm_data).to_csv(os.path.join(dataset_dir, 'group_members.csv'), index=False)

    # 4. business_accounts.csv
    b_categories = ['banking', 'e-commerce', 'travel', 'real_estate', 'promotional', 'education', 'logistics']
    b_data = []
    for idx, b in enumerate(businesses):
        cat = b_categories[idx % len(b_categories)]
        b_num = b.split('_')[1] if '_' in b else str(idx)
        is_ver = True if b in ['business_001', 'business_002', 'business_003', 'business_060', 'business_061', 'business_070'] else False
        spam_rep = 25 if not is_ver and idx % 3 == 0 else (2 if is_ver else 8)
        b_data.append({
            'business_id': b,
            'business_name': f'Biz_{b_num}_{cat}',
            'category': cat,
            'is_verified': is_ver,
            'trust_score': round(0.95 if is_ver else (0.35 if spam_rep > 15 else 0.70), 2),
            'total_spam_reports': spam_rep
        })
    pd.DataFrame(b_data).to_csv(os.path.join(dataset_dir, 'business_accounts.csv'), index=False)

    # 5. user_business_history.csv
    ubh_data = []
    for u in users:
        for idx, b in enumerate(businesses[:6]):
            is_opted = True if idx % 2 == 0 else False
            ubh_data.append({
                'user_id': u,
                'business_id': b,
                'interaction_count': 12 if is_opted else 1,
                'is_opted_in': is_opted,
                'open_rate': 0.85 if is_opted else 0.10,
                'user_spam_reports': 0 if is_opted else (1 if idx % 3 == 0 else 0),
                'last_interaction': '2026-07-25'
            })
    pd.DataFrame(ubh_data).to_csv(os.path.join(dataset_dir, 'user_business_history.csv'), index=False)

    # 6. images.csv
    img_data = [
        {'media_id': 'img_002', 'image_path': 'media/img_002.jpg', 'ocr_extracted_text': 'Airline Ticket Refund Receipt. Verified Transaction. Booking Ref: Airline 9921', 'detected_labels': 'receipt, document, travel', 'poster_category': 'transaction'},
        {'media_id': 'img_003', 'image_path': 'media/img_003.jpg', 'ocr_extracted_text': 'Ladakh Adventure Travel Poster. 7 Nights Package @ Rs 17999. Special Discount Offer', 'detected_labels': 'mountains, travel poster, banner', 'poster_category': 'promotion'},
        {'media_id': 'img_004', 'image_path': 'media/img_004.jpg', 'ocr_extracted_text': 'Sprint Deployment Sync Agenda. Release Rollback Checklist & Open Issues', 'detected_labels': 'slides, code, agenda', 'poster_category': 'work'},
        {'media_id': 'img_007', 'image_path': 'media/img_007.jpg', 'ocr_extracted_text': 'Shopee Delivery Service Slip. Tracking #SHP88321. Pickup 2-5 PM Today', 'detected_labels': 'courier, receipt, package', 'poster_category': 'logistics'},
        {'media_id': 'img_008', 'image_path': 'media/img_008.jpg', 'ocr_extracted_text': 'Blue Denim Jacket Photo & Kurtas Clearance Sale Gate 2', 'detected_labels': 'clothing, fashion, item photo', 'poster_category': 'personal_sell'},
        {'media_id': 'img_010', 'image_path': 'media/img_010.jpg', 'ocr_extracted_text': 'Mega Shopping Sale 50% OFF. Exclusive Benefit for Loyalty Members', 'detected_labels': 'sale banner, offer, promo', 'poster_category': 'promotion'},
        {'media_id': 'img_011', 'image_path': 'media/img_011.jpg', 'ocr_extracted_text': 'School Official Circular: Field Trip Permission Form & Guidelines', 'detected_labels': 'official document, school letterhead', 'poster_category': 'education'},
        {'media_id': 'img_012', 'image_path': 'media/img_012.jpg', 'ocr_extracted_text': 'Faculty Advising Notice: Deadline for Internship Approval Forms is Today 5 PM', 'detected_labels': 'university notice, deadline alert', 'poster_category': 'urgent_education'},
        {'media_id': 'img_023', 'image_path': 'media/img_023.jpg', 'ocr_extracted_text': 'Fire Safety Maintenance Notice. Elevators Paused 9 AM - 11 AM Tomorrow', 'detected_labels': 'building notice, warning', 'poster_category': 'building_alert'},
        {'media_id': 'img_024', 'image_path': 'media/img_024.jpg', 'ocr_extracted_text': 'Financial Market Update Chart: Nvidia TSMC Earnings Comparison', 'detected_labels': 'stock chart, market research', 'poster_category': 'market_news'},
        {'media_id': 'img_025', 'image_path': 'media/img_025.jpg', 'ocr_extracted_text': 'Airport Road Real Estate Plots Sale. Token Rs 11000 Launch Price Offer', 'detected_labels': 'property flyer, plot map', 'poster_category': 'promotional_real_estate'},
    ]
    pd.DataFrame(img_data).to_csv(os.path.join(dataset_dir, 'images.csv'), index=False)

    # 7. voice_notes.csv
    vn_data = [
        {'media_id': 'vn_004', 'audio_path': 'media/vn_004.mp3', 'duration_seconds': 14, 'transcript': 'Hey please remember to pack the project hardware kit before leaving for lab today.', 'speaker_id': 'u_049'},
        {'media_id': 'vn_005', 'audio_path': 'media/vn_005.mp3', 'duration_seconds': 8, 'transcript': 'Are we still meeting at the cafeteria at 4 PM or moved to library?', 'speaker_id': 'u_050'},
        {'media_id': 'vn_006', 'audio_path': 'media/vn_006.mp3', 'duration_seconds': 22, 'transcript': 'Hi Arun, calling about the package mixup at Bluebell apartments. Give me a call back.', 'speaker_id': 'u_051'},
        {'media_id': 'vn_007', 'audio_path': 'media/vn_007.mp3', 'duration_seconds': 18, 'transcript': 'Faculty office reminder regarding supervisor signature on the internship form.', 'speaker_id': 'u_052'},
        {'media_id': 'vn_008', 'audio_path': 'media/vn_008.mp3', 'duration_seconds': 30, 'transcript': 'Emergency alert: water supply shut off in block C due to pipe repair until 6 PM.', 'speaker_id': 'u_053'},
        {'media_id': 'vn_009', 'audio_path': 'media/vn_009.mp3', 'duration_seconds': 11, 'transcript': 'Can you share the UPI payment screenshot once you complete the transfer?', 'speaker_id': 'u_054'},
        {'media_id': 'vn_012', 'audio_path': 'media/vn_012.mp3', 'duration_seconds': 15, 'transcript': 'We updated the deployment scripts. Check Slack channel for details.', 'speaker_id': 'u_048'},
        {'media_id': 'vn_014', 'audio_path': 'media/vn_014.mp3', 'duration_seconds': 25, 'transcript': 'Hi, mom sent the homemade snacks package with your cousin. Pick up from hostel gate.', 'speaker_id': 'u_049'},
    ]
    pd.DataFrame(vn_data).to_csv(os.path.join(dataset_dir, 'voice_notes.csv'), index=False)

    # 8. daily_notification_summary.csv
    dns_data = []
    for u in users:
        dns_data.append({
            'user_id': u,
            'date': '2026-07-30',
            'total_received': 45 if u in ['u_002', 'u_007', 'u_011'] else 15,
            'notify_count': 10,
            'digest_count': 25,
            'mute_count': 10,
            'load_level': 'heavy' if u in ['u_002', 'u_007', 'u_011'] else 'medium'
        })
    pd.DataFrame(dns_data).to_csv(os.path.join(dataset_dir, 'daily_notification_summary.csv'), index=False)

    # 9. message_history.csv & sample_messages.csv
    hist_data = [
        {'message_id': 'msg_h001', 'user_id': 'u_002', 'conversation_type': 'business', 'sender_id': 'business_002', 'message_text': 'Dear Customer, your card payment update is now available on banking portal.', 'action': 'notify', 'message_type': 'payment', 'created_at': '2026-07-01 10:00'},
        {'message_id': 'msg_h002', 'user_id': 'u_028', 'conversation_type': 'personal', 'sender_id': 'u_049', 'message_text': 'Urgent security verification: send 6 digit code immediately to unlock account.', 'action': 'mute', 'message_type': 'scam', 'created_at': '2026-07-02 11:00'},
        {'message_id': 'msg_h003', 'user_id': 'u_034', 'conversation_type': 'personal', 'sender_id': 'u_050', 'message_text': 'Hi Arun, checking about package mixup at Bluebell apartments courier desk.', 'action': 'notify', 'message_type': 'personal', 'created_at': '2026-07-03 12:00'},
        {'message_id': 'msg_h004', 'user_id': 'u_011', 'conversation_type': 'group', 'sender_id': 'u_053', 'message_text': 'Admin notice penalty list finalized. Pay via QR immediately or access card blocked.', 'action': 'mute', 'message_type': 'scam', 'created_at': '2026-07-04 13:00'},
        {'message_id': 'msg_h005', 'user_id': 'u_007', 'conversation_type': 'group', 'sender_id': 'u_051', 'message_text': 'Forward to ten people for blessings. Luck changes when shared with groups.', 'action': 'mute', 'message_type': 'forward', 'created_at': '2026-07-05 14:00'},
        {'message_id': 'msg_h006', 'user_id': 'u_019', 'conversation_type': 'business', 'sender_id': 'business_061', 'message_text': 'Ride update: pickup status changed. Check latest driver arrival in app.', 'action': 'notify', 'message_type': 'business_update', 'created_at': '2026-07-06 15:00'},
        {'message_id': 'msg_h007', 'user_id': 'u_032', 'conversation_type': 'group', 'sender_id': 'u_048', 'message_text': 'Selling denim jacket and kurta set near Gate 2. DM if interested.', 'action': 'digest', 'message_type': 'event', 'created_at': '2026-07-07 16:00'},
        {'message_id': 'msg_h008', 'user_id': 'u_033', 'conversation_type': 'personal', 'sender_id': 'u_049', 'message_text': 'Reminder Faculty Advising internship approval forms close today 5 PM.', 'action': 'notify', 'message_type': 'urgent', 'created_at': '2026-07-08 17:00'},
        {'message_id': 'msg_h009', 'user_id': 'u_003', 'conversation_type': 'group', 'sender_id': 'u_050', 'message_text': 'Limited travel deal Ladakh 7 nights from Rs 17999. Reply STOP to unsubscribe.', 'action': 'mute', 'message_type': 'promotion', 'created_at': '2026-07-09 18:00'},
        {'message_id': 'msg_h010', 'user_id': 'u_009', 'conversation_type': 'personal', 'sender_id': 'u_051', 'message_text': 'Refund approved for ticket. Verify wallet details before midnight.', 'action': 'notify', 'message_type': 'payment', 'created_at': '2026-07-10 19:00'},
        {'message_id': 'msg_h011', 'user_id': 'u_009', 'conversation_type': 'group', 'sender_id': 'u_052', 'message_text': '7 PM sync is still on. Bring deployment notes and rollback questions.', 'action': 'notify', 'message_type': 'event', 'created_at': '2026-07-11 20:00'},
        {'message_id': 'msg_h012', 'user_id': 'u_010', 'conversation_type': 'business', 'sender_id': 'business_001', 'message_text': 'Shopee return pickup today 2-5 PM. Keep item packed with accessories.', 'action': 'notify', 'message_type': 'business_update', 'created_at': '2026-07-12 21:00'},
        {'message_id': 'msg_h013', 'user_id': 'u_004', 'conversation_type': 'personal', 'sender_id': 'u_053', 'message_text': 'Market note Nvidia TSMC semiconductor earnings research links.', 'action': 'digest', 'message_type': 'business_update', 'created_at': '2026-07-13 22:00'},
        {'message_id': 'msg_h014', 'user_id': 'u_020', 'conversation_type': 'business', 'sender_id': 'business_091', 'message_text': 'Final plots near airport road. Pay token Rs 11000 to block plot.', 'action': 'mute', 'message_type': 'promotion', 'created_at': '2026-07-14 23:00'},
        {'message_id': 'msg_h015', 'user_id': 'u_036', 'conversation_type': 'business', 'sender_id': 'business_092', 'message_text': 'Fire alarm test tomorrow 9 AM to 11 AM. Elevators pause.', 'action': 'digest', 'message_type': 'event', 'created_at': '2026-07-15 09:00'},
        {'message_id': 'msg_h016', 'user_id': 'u_037', 'conversation_type': 'group', 'sender_id': 'u_054', 'message_text': 'School circular attached for tomorrow field trip sign consent.', 'action': 'notify', 'message_type': 'urgent', 'created_at': '2026-07-16 10:00'},
    ]
    pd.DataFrame(hist_data).to_csv(os.path.join(dataset_dir, 'message_history.csv'), index=False)
    pd.DataFrame(hist_data).to_csv(os.path.join(dataset_dir, 'sample_messages.csv'), index=False)

    # 10. message_events.csv
    me_data = []
    for h in hist_data:
        me_data.append({
            'message_id': h['message_id'],
            'user_id': h['user_id'],
            'event_type': 'open' if h['action']=='notify' else ('mute' if h['action']=='mute' else 'ignore'),
            'timestamp': h['created_at']
        })
    pd.DataFrame(me_data).to_csv(os.path.join(dataset_dir, 'message_events.csv'), index=False)

    # Create dummy media files
    for img in img_data:
        p = os.path.join(dataset_dir, img['image_path'])
        if not os.path.exists(p):
            with open(p, 'wb') as f:
                f.write(b'RIFF....WEBPVP8 ... dummy image bytes ...')

    for vn in vn_data:
        p = os.path.join(dataset_dir, vn['audio_path'])
        if not os.path.exists(p):
            with open(p, 'wb') as f:
                f.write(b'ID3.... dummy audio bytes ...')

    print('Successfully generated all 13 dataset files in dataset/!')

if __name__ == '__main__':
    generate_datasets()
