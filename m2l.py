import numpy as np

class LaMoGenFullExtractor:
    def __init__(self, fps=20):
        self.fps = fps
        
        self.J = {
            'pelvis': 0, 'l_hip': 1, 'r_hip': 2, 'spine1': 3, 'l_knee': 4, 'r_knee': 5, 
            'spine2': 6, 'l_foot': 7, 'r_foot': 8, 'spine3': 9, 'neck': 12, 'head': 15,
            'l_shoulder': 16, 'r_shoulder': 17, 'l_elbow': 18, 'r_elbow': 19,
            'l_hand': 20, 'r_hand': 21
        }
        
        self.hold_thresh_foot = 0.015
        self.hold_thresh_hand = 0.0005

    def canonicalize_poses(self, poses):
        T = poses.shape[0]
        canon_poses = np.zeros_like(poses)
        
        for t in range(T):
            pelvis = poses[t, self.J['pelvis']]
            centered = poses[t] - pelvis
            
            l_hip = centered[self.J['l_hip']]
            r_hip = centered[self.J['r_hip']]
            
            x_vec = l_hip - r_hip 
            x_vec[2] = 0 
            norm_x = np.linalg.norm(x_vec)
            x_vec = (x_vec / norm_x) if norm_x > 1e-6 else np.array([1.0, 0.0, 0.0])
            
            z_vec = np.array([0.0, 0.0, 1.0])
            y_vec = np.cross(z_vec, x_vec)
            
            R = np.vstack([x_vec, y_vec, z_vec])
            canon_poses[t] = centered @ R.T
            
        return canon_poses

    def get_dir_level(self, pos, part='lower'):
        a, b, c = pos[0], pos[1], pos[2]
        
        if part == 'lower':
            dir_x = "R" if a < -0.1 else ("L" if a > 0.3 else "M")
            dir_y = "F" if b < -0.15 else ("B" if b > -0.05 else "M")
            level = "Hi." if c > 0 else ("Lo." if c > -0.8 else "Mi.")
        else: 
            dir_x = "R" if a < -0.1 else ("L" if a > 0.3 else "M")
            dir_y = "F" if b < -0.2 else ("B" if b > 0.1 else "M")
            level = "Lo." if c < -0.2 else ("Hi." if c > 0.1 else "Mi.")
            
        return f"{dir_x}/{dir_y}", level
    def get_bend(self, p_parent, p_mid, p_child):
        v1 = p_mid - p_parent 
        v2 = p_child - p_mid
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6: return 0
        
        cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_theta))
        return min(int(angle_deg // 30), 5)

    def get_orientation_horiz(self, left_joint, right_joint):
        x_vec = left_joint - right_joint
        forward_vec = np.array([x_vec[1], -x_vec[0]])
        norm_f = np.linalg.norm(forward_vec)
        forward_vec = (forward_vec / norm_f) if norm_f > 1e-6 else np.array([0.0, -1.0])
        
        angle = np.arctan2(forward_vec[1], forward_vec[0]) - np.arctan2(-1.0, 0.0)
        angle_deg = (np.degrees(angle) + 360) % 360
        return int((angle_deg + 22.5) // 45) % 8
        
    def get_orientation_vert(self, p_bottom, p_top):
        vec = p_top - p_bottom
        pitch = np.degrees(np.arctan2(vec[2], np.linalg.norm(vec[:2])))
        if pitch > 30: return "Up"
        elif pitch < -30: return "Down"
        return "Mid"

    def get_moving_effort(self, v_mag):
        if v_mag <= 0.1: return 0
        elif v_mag <= 0.5: return 1
        elif v_mag <= 1.0: return 2
        elif v_mag <= 2.0: return 3
        else: return 4

    def extract_full_frame_features(self, canon_poses, orig_poses):
        T = canon_poses.shape[0]
        frames =[]
        
        for t in range(T):
            feat = {}
            if t > 0:
                v_pelvis = (orig_poses[t, self.J['pelvis']] - orig_poses[t-1, self.J['pelvis']]) * self.fps
                disp_l_foot = np.linalg.norm(orig_poses[t, self.J['l_foot']] - orig_poses[t-1, self.J['l_foot']])
                disp_r_foot = np.linalg.norm(orig_poses[t, self.J['r_foot']] - orig_poses[t-1, self.J['r_foot']])
                disp_l_hand = np.linalg.norm(orig_poses[t, self.J['l_hand']] - orig_poses[t-1, self.J['l_hand']])
                disp_r_hand = np.linalg.norm(orig_poses[t, self.J['r_hand']] - orig_poses[t-1, self.J['r_hand']])
            else:
                v_pelvis, disp_l_foot, disp_r_foot, disp_l_hand, disp_r_hand = np.zeros(3), 0, 0, 0, 0

            global_hold = np.linalg.norm(v_pelvis) < self.hold_thresh_foot if t > 0 else True

            orient_h = self.get_orientation_horiz(orig_poses[t, self.J['l_hip']], orig_poses[t, self.J['r_hip']])
            orient_v = self.get_orientation_vert(orig_poses[t, self.J['pelvis']], orig_poses[t, self.J['spine1']])
            
            eff_h = self.get_moving_effort(np.linalg.norm(v_pelvis[0:2]))
            eff_v = self.get_moving_effort(np.linalg.norm(v_pelvis[1:3]))
            
            feat['Support-Both'] = {'Orient_H': orient_h, 'Orient_V': orient_v, 'Effort_H': eff_h, 'Effort_V': eff_v, '_is_hold': global_hold}

            for side, g_name in[('l', 'Support-L'), ('r', 'Support-R')]:
                dir_, lvl = self.get_dir_level(canon_poses[t, self.J[f'{side}_foot']], 'lower')
                k_bend = self.get_bend(canon_poses[t, self.J[f'{side}_hip']], canon_poses[t, self.J[f'{side}_knee']], canon_poses[t, self.J[f'{side}_foot']])
                h_bend = self.get_bend(canon_poses[t, self.J['pelvis']], canon_poses[t, self.J[f'{side}_hip']], canon_poses[t, self.J[f'{side}_knee']])
                hold = (disp_l_foot if side == 'l' else disp_r_foot) < self.hold_thresh_foot if t > 0 else True
                feat[g_name] = {'Dir': dir_, 'Level': lvl, 'Knee_Bend': k_bend, 'Hip_Bend': h_bend, 'Hold': hold, '_is_hold': hold}

            for side, g_name in[('l', 'Upper-L'), ('r', 'Upper-R')]:
                hand_dir, hand_lvl = self.get_dir_level(canon_poses[t, self.J[f'{side}_hand']], 'upper')
                e_bend = self.get_bend(canon_poses[t, self.J[f'{side}_shoulder']], canon_poses[t, self.J[f'{side}_elbow']], canon_poses[t, self.J[f'{side}_hand']])
                s_bend = self.get_bend(canon_poses[t, self.J['spine2']], canon_poses[t, self.J[f'{side}_shoulder']], canon_poses[t, self.J[f'{side}_elbow']])
                hold = (disp_l_hand if side == 'l' else disp_r_hand) < self.hold_thresh_hand if t > 0 else True
                feat[g_name] = {'Dir': hand_dir, 'Level': hand_lvl, 'Elbow_Bend': e_bend, 'Shoulder_Bend': s_bend, 'Hold': hold, '_is_hold': hold}

            head_o_h = self.get_orientation_horiz(orig_poses[t, self.J['l_shoulder']], orig_poses[t, self.J['r_shoulder']])
            head_o_v = self.get_orientation_vert(orig_poses[t, self.J['neck']], orig_poses[t, self.J['head']])
            sp_bend = self.get_bend(canon_poses[t, self.J['pelvis']], canon_poses[t, self.J['spine2']], canon_poses[t, self.J['neck']])
            
            feat['Torso'] = {'Head_Orient_H': head_o_h, 'Head_Orient_V': head_o_v, 'Spine_Bend': sp_bend, '_is_hold': global_hold}

            frames.append(feat)
        return frames
    
    def get_representative_state(self, start_t, end_t, g, frame_features, canon_poses):
        ee_map = {
            'Support-L': self.J['l_foot'], 'Support-R': self.J['r_foot'],
            'Upper-L': self.J['l_hand'], 'Upper-R': self.J['r_hand']
        }
        
        if g in ee_map:
            ee_idx = ee_map[g]
            # 取出这段区间内的伸展距离
            dists = np.array([np.linalg.norm(canon_poses[t, ee_idx]) for t in range(start_t, end_t+1)])
            
            window = min(3, len(dists))
            if window >= 3:
                smoothed_dists = np.convolve(dists, np.ones(window)/window, mode='same')
            else:
                smoothed_dists = dists
                
            peak_idx = start_t + np.argmax(smoothed_dists)
            
            result = dict(frame_features[peak_idx][g])
            result.pop('_is_hold', None)
            return result
        else:
            agg_feat = {}
            for attr in frame_features[start_t][g].keys():
                if attr == '_is_hold': continue
                vals =[f[g][attr] for f in frame_features[start_t:end_t+1]]
                agg_feat[attr] = max(set(vals), key=vals.count)
            return agg_feat

    def segment_and_aggregate(self, frame_features, canon_poses):
        groups = frame_features[0].keys()
        result = {g:[] for g in groups}
        T = len(frame_features)
        
        for g in groups:
            raw_intervals =[]
            start_t = 0
            for t in range(1, T):
                is_boundary = frame_features[t][g]['_is_hold'] != frame_features[t-1][g]['_is_hold']
                            
                if is_boundary or t == T - 1:
                    end_t = t if is_boundary else t + 1
                    
                    agg_feat = self.get_representative_state(start_t, end_t-1, g, frame_features, canon_poses)
                        
                    raw_intervals.append({
                        'start_frame': start_t,
                        'end_frame': end_t - 1,
                        'state': agg_feat
                    })
                    start_t = t
                    
            merged_intervals =[]
            for itv in raw_intervals:
                if not merged_intervals:
                    merged_intervals.append(itv)
                else:
                    if merged_intervals[-1]['state'] == itv['state']:
                        merged_intervals[-1]['end_frame'] = itv['end_frame']
                    else:
                        merged_intervals.append(itv)
            
            for itv in merged_intervals:
                itv['duration_sec'] = round((itv['end_frame'] - itv['start_frame'] + 1) / self.fps, 2)
                
            result[g] = merged_intervals
                    
        return result

    def process(self, poses):
        poses_zup = poses.copy()
        poses_zup[:, :, 1] = poses[:, :, 2] 
        poses_zup[:, :, 2] = poses[:, :, 1] 
        
        canon_poses = self.canonicalize_poses(poses_zup)
        frame_features = self.extract_full_frame_features(canon_poses, poses_zup)
        return self.segment_and_aggregate(frame_features, canon_poses)

    def format_for_llm(self, independent_intervals):
        text = "=== Labanotation Abstract Sequences ===\n"
        for group, intervals in independent_intervals.items():
            text += f"\n[{group}] Sequence:\n"
            for i, itv in enumerate(intervals):
                dur = itv['duration_sec']
                st = itv['state']
                
                if group == 'Support-Both':
                    desc = f"Orient(H:{st['Orient_H']}, V:{st['Orient_V']}) | Effort(H:{st['Effort_H']}, V:{st['Effort_V']})"
                elif group == 'Torso':
                    desc = f"Head_Orient(H:{st['Head_Orient_H']}, V:{st['Head_Orient_V']}) | Spine_Bend:{st['Spine_Bend']}"
                else: 
                    act = "Hold" if st['Hold'] else "Move"
                    desc = f"{act} | Dir:{st['Dir']} | Lvl:{st['Level']}"
                    if 'Knee_Bend' in st: desc += f" | HipB:{st['Hip_Bend']} | KneeB:{st['Knee_Bend']}"
                    else: desc += f" | ShldB:{st['Shoulder_Bend']} | ElbwB:{st['Elbow_Bend']}"
                
                text += f"  - Event {i+1} ({dur}s): {desc}\n"
        return text