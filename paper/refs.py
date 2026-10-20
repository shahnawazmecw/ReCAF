"""Reference database (Elsevier numbered style). Keys are cited in the text as {key} or {key1,key2}.
Bibliographic data of the collected papers were taken from the PDFs in ../related_papers and ../ (first pages)."""

REFS = {
    # ---- comparison papers (re-implemented as baselines B1-B6)
    'gao2026': 'P. Gao, Z. Wang, S. Yu, C. Song, H. Yu, Reliable and trustworthy local–global hierarchical framework for intrusion detection in 6G-IoT networks, IEEE Internet Things J. 13 (5) (2026) 8077–8091. https://doi.org/10.1109/JIOT.2025.3609811',
    'alotaibi2027': 'M. Alotaibi, M. Hassanin, N. Moustafa, I. Radwan, KAN–LSTM: Benchmarking Kolmogorov–Arnold networks for cyber security threat detection in IoT networks, Ad Hoc Netw. 195 (2027) 104427. https://doi.org/10.1016/j.adhoc.2026.104427',
    'ridoy2026': 'A.R. Ridoy, A.K. Biswas, Adaptive intrusion detection systems: Leveraging meta-learning for improved cybersecurity, IEEE Trans. Netw. Serv. Manag. 23 (2026) 5662–5677. https://doi.org/10.1109/TNSM.2026.3706597',
    'yang2025': 'L. Yang, S. Naser, A. Shami, S. Muhaidat, L. Ong, M. Debbah, Toward zero touch networks: Cross-layer automated security solutions for 6G wireless networks, IEEE Trans. Commun. 73 (9) (2025) 7650–7679. https://doi.org/10.1109/TCOMM.2025.3547764',
    'akhi2026': 'M. Akhi, C. Eising, L.L. Dhirani, Securing IoT using lightweight TCN for edge deployment on Raspberry Pi 4, IEEE Open J. Commun. Soc. (2026). https://doi.org/10.1109/OJCOMS.2025.3649498',
    'jamshidi2025': 'S. Jamshidi, A. Amirnia, A. Nikanjam, K.W. Nafi, F. Khomh, S. Keivanpour, Self-adaptive cyber defense for sustainable IoT: A DRL-based IDS optimizing security and energy efficiency, J. Netw. Comput. Appl. 239 (2025) 104176. https://doi.org/10.1016/j.jnca.2025.104176',
    # ---- IDS for IoT / CPS
    'rahaman2026': 'M.F. Rahaman, M.F. Saiyed, I. Al-Anbagi, R. Gokaraju, A domain-informed hierarchical federated learning framework for DDoS detection in WSN for critical infrastructure, IEEE Trans. Netw. Serv. Manag. 23 (2026) 4586–4602. https://doi.org/10.1109/TNSM.2026.3693112',
    'fahim2025': 'M. Fahim-Ul-Islam, A. Chakrabarty, H.S. Hakimi, S.S. Maidin, FedWGCA: A federated learning based AAV intrusion detection with gradient clipping and attention-based neural networks, IEEE Open J. Comput. Soc. (2025). https://doi.org/10.1109/OJCS.2025.3616394',
    'dey2026': 'M. Dey, S. Sharma, A.K. Das, S. Prajapat, Y. Park, Secure federated maximum entropy classifier for intrusion detection in IoT consumer electronics, IEEE Trans. Consum. Electron. 72 (2) (2026) 4246–4257. https://doi.org/10.1109/TCE.2026.3665219',
    'bi2025': 'S. Bi, J. Wang, J. Song, P. Li, L. Li, Research on the intrusion detection model for power Internet of Things combining deep belief network and BiLSTM, J. Cyber Secur. Mobil. 14 (3) (2025) 653–672. https://doi.org/10.13052/jcsm2245-1439.1436',
    'ghorbani2025': 'M. Ghorbani, A. Ghassemi, M. Alikhani, H. Khaloozadeh, A. Nikoofard, Using Kolmogorov–Arnold network for cyber–physical system security: A fast and efficient approach, Int. J. Crit. Infrastruct. Prot. 50 (2025) 100768. https://doi.org/10.1016/j.ijcip.2025.100768',
    'quincozes2022': 'S.E. Quincozes, D. Mossé, D. Passos, C. Albuquerque, L.S. Ochi, V.F. dos Santos, On the performance of GRASP-based feature selection for CPS intrusion detection, IEEE Trans. Netw. Serv. Manag. 19 (1) (2022) 614–626. https://doi.org/10.1109/TNSM.2021.3088763',
    'zhang2026': 'Z. Zhang, S. Rahman, Intrusion detection and mitigation system for smart inverters based on machine learning and environmental sensors, J. Mod. Power Syst. Clean Energy 14 (4) (2026). https://doi.org/10.35833/MPCE.2025.000713',
    'yangj2025': 'J. Yang, V. Govindarajan, L.Y. Por, Z.A. Shaikh, Q. Xin, P. Bhattacharya, A.A. Khan, Y. Wang, DDoS attack detection in consumer IoT-based healthcare systems using improved off-policy proximal policy optimization and generative adversarial network, IEEE Trans. Consum. Electron. 71 (4) (2025) 11662–11675. https://doi.org/10.1109/TCE.2025.3605098',
    # ---- anomaly detection, missing / corrupted data
    'li2026imadp': 'W. Li, Y. Yao, N. Zhang, C. Sheng, Z. Ran, W. Yang, IMADP: Imputation-based anomaly detection in SCADA systems via adversarial diffusion process, IEEE Trans. Netw. Serv. Manag. 23 (2026) 3166–3179. https://doi.org/10.1109/TNSM.2026.3670062',
    'zhu2025': 'S. Zhu, Y. Li, K. Xu, J. Xu, Partially-supervised graph derivation network with meta-learning for time-series anomaly detection, IEEE Internet Things J. 12 (13) (2025) 25472–25486. https://doi.org/10.1109/JIOT.2025.3558273',
    'tightiz2026': 'L. Tightiz, L.M. Dang, S. Padmanaban, H. Yang, Enhancing smart grid cybersecurity: Multiobjective optimization of Informer-based FDIA detection with adversarial defense mechanisms, IEEE Sens. J. 26 (20) (2026) 30746–30764. https://doi.org/10.1109/JSEN.2026.3724932',
    'chen2026': 'Y.-X. Chen, X.-M. Sun, X.-F. Wang, T. Sui, Honeypot-driven proactive detection network for attacks in smart grids, IEEE Trans. Autom. Sci. Eng. 23 (2026) 8415–8424. https://doi.org/10.1109/TASE.2026.3681594',
    'shao2025': 'S. Shao, T. Gu, Y. Nie, Z. Ji, F. Wu, Z. Ba, Y. Ji, K. Ren, G. Sun, An active defense adjudication method based on adaptive anomaly sensing for mimic IoT, IEEE Trans. Serv. Comput. 18 (1) (2025) 57–71. https://doi.org/10.1109/TSC.2024.3436673',
    # ---- multi-source fusion in security
    'sahu2022': 'A. Sahu, K. Davis, Inter-domain fusion for enhanced intrusion detection in power systems: An evidence theoretic and meta-heuristic approach, Sensors 22 (6) (2022) 2100. https://doi.org/10.3390/s22062100',
    'singh2026': 'P. Singh, Y. Huang, H. Li, G. Oikonomou, J. Pope, Multi-modal model for embedding network and audit data for IoT anomaly detection, in: Proc. 12th Int. Conf. Inf. Syst. Secur. Privacy (ICISSP), 2026.',
    'anusha2026': 'R.S. Anusha, S.P. Shiva Prakash, K. Krinkin, Behavior-driven real-time risk assessment for secure fusion of social IoT and digital twins, IEEE Internet Things J. 13 (10) (2026) 20600–20618. https://doi.org/10.1109/JIOT.2026.3665536',
    'yazdinejad2026': 'A. Yazdinejad, H. Karimipour, T. Halabi, Toward stress-adaptive cyber defense: Cognitive–physiological synchronization in IoT environments, IEEE Internet Things J. 13 (7) (2026) 13832–13848. https://doi.org/10.1109/JIOT.2026.3656466',
    'fan2026': 'Y. Fan, J. Zhao, M. Yue, Adaptive privacy preserving federated learning for virtual power plant cyberattack detection, IEEE Trans. Smart Grid 17 (3) (2026) 2357–2369. https://doi.org/10.1109/TSG.2025.3646627',
    # ---- reviews / strategic defence / trade-offs
    'abshari2026': 'D. Abshari, M. Sridhar, Cyber-physical systems security: A comprehensive review of anomaly detection techniques, Internet Things 37 (2026) 101938. https://doi.org/10.1016/j.iot.2026.101938',
    'ahmad2026': 'H.B. Ahmad, H. Gao, N. Latif, Graph intelligence for IoT and CPS security: From connectivity patterns to cyber-physical reasoning, Comput. Sci. Rev. 61 (2026) 100978. https://doi.org/10.1016/j.cosrev.2026.100978',
    'saiyed2025': 'M.F. Saiyed, I. Al-Anbagi, A game theoretic model for strategic defence selection against DDoS attacks in IoT networks, IEEE Trans. Netw. Serv. Manag. 22 (5) (2025) 4509–4524. https://doi.org/10.1109/TNSM.2025.3589901',
    'li2024': 'Y. Li, L. Liang, Y. Jia, W. Wen, C. Tang, Z. Chen, Blockchain for data sharing at the network edge: Trade-off between capability and security, IEEE/ACM Trans. Netw. 32 (3) (2024) 2616–2630. https://doi.org/10.1109/TNET.2024.3364023',
    # ---- dataset
    'ferrag2022': 'M.A. Ferrag, O. Friha, D. Hamouda, L. Maglaras, H. Janicke, Edge-IIoTset: A new comprehensive realistic cyber security dataset of IoT and IIoT applications for centralized and federated learning, IEEE Access 10 (2022) 40281–40306. https://doi.org/10.1109/ACCESS.2022.3165809',
    'moustafa2021': 'N. Moustafa, A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets, Sustain. Cities Soc. 72 (2021) 102994. https://doi.org/10.1016/j.scs.2021.102994',
    'alsaedi2020': 'A. Alsaedi, N. Moustafa, Z. Tari, A. Mahmood, A. Anwar, TON_IoT telemetry dataset: A new generation dataset of IoT and IIoT for data-driven intrusion detection systems, IEEE Access 8 (2020) 165130–165150. https://doi.org/10.1109/ACCESS.2020.3022862',
    'booij2022': 'T.M. Booij, I. Chiscop, E. Meeuwissen, N. Moustafa, F.T.H. den Hartog, ToN_IoT: The role of heterogeneity and the need for standardization of features and attack types in IoT network intrusion data sets, IEEE Internet Things J. 9 (1) (2022) 485–496. https://doi.org/10.1109/JIOT.2021.3085194',
    # ---- evidence theory, uncertainty, fusion, change detection
    'sensoy2018': 'M. Sensoy, L. Kaplan, M. Kandemir, Evidential deep learning to quantify classification uncertainty, in: Adv. Neural Inf. Process. Syst. 31, 2018, pp. 3179–3189.',
    'josang2016': 'A. Jøsang, Subjective Logic: A Formalism for Reasoning Under Uncertainty, Springer, Cham, 2016.',
    'dempster1967': 'A.P. Dempster, Upper and lower probabilities induced by a multivalued mapping, Ann. Math. Stat. 38 (2) (1967) 325–339.',
    'shafer1976': 'G. Shafer, A Mathematical Theory of Evidence, Princeton University Press, Princeton, 1976.',
    'yager1987': 'R.R. Yager, On the Dempster–Shafer framework and new combination rules, Inf. Sci. 41 (2) (1987) 93–137. https://doi.org/10.1016/0020-0255(87)90007-7',
    'han2023': 'Z. Han, C. Zhang, H. Fu, J.T. Zhou, Trusted multi-view classification with dynamic evidential fusion, IEEE Trans. Pattern Anal. Mach. Intell. 45 (2) (2023) 2551–2566. https://doi.org/10.1109/TPAMI.2022.3171983',
    'kittler1998': 'J. Kittler, M. Hatef, R.P.W. Duin, J. Matas, On combining classifiers, IEEE Trans. Pattern Anal. Mach. Intell. 20 (3) (1998) 226–239. https://doi.org/10.1109/34.667881',
    'wolpert1992': 'D.H. Wolpert, Stacked generalization, Neural Netw. 5 (2) (1992) 241–259.',
    'genest1986': 'C. Genest, J.V. Zidek, Combining probability distributions: A critique and an annotated bibliography, Stat. Sci. 1 (1) (1986) 114–135. https://doi.org/10.1214/ss/1177013825',
    'page1954': 'E.S. Page, Continuous inspection schemes, Biometrika 41 (1–2) (1954) 100–115. https://doi.org/10.2307/2333009',
    'lamport1982': 'L. Lamport, R. Shostak, M. Pease, The Byzantine generals problem, ACM Trans. Program. Lang. Syst. 4 (3) (1982) 382–401. https://doi.org/10.1145/357172.357176',
    # ---- ML-security methodology and tools
    'sommer2010': 'R. Sommer, V. Paxson, Outside the closed world: On using machine learning for network intrusion detection, in: Proc. IEEE Symp. Security and Privacy, 2010, pp. 305–316.',
    'arp2022': "D. Arp, E. Quiring, F. Pendlebury, A. Warnecke, F. Pierazzi, C. Wressnegger, L. Cavallaro, K. Rieck, Dos and don'ts of machine learning in computer security, in: Proc. 31st USENIX Security Symp., 2022, pp. 3971–3988.",
    'demsar2006': 'J. Demšar, Statistical comparisons of classifiers over multiple data sets, J. Mach. Learn. Res. 7 (2006) 1–30.',
    'pedregosa2011': 'F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, et al., Scikit-learn: Machine learning in Python, J. Mach. Learn. Res. 12 (2011) 2825–2830.',
    'liu2025kan': 'Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T.Y. Hou, M. Tegmark, KAN: Kolmogorov–Arnold networks, in: Proc. 13th Int. Conf. Learn. Represent. (ICLR), 2025.',
    'bai2018': 'S. Bai, J.Z. Kolter, V. Koltun, An empirical evaluation of generic convolutional and recurrent networks for sequence modeling, arXiv:1803.01271, 2018.',
    'liu2008': 'F.T. Liu, K.M. Ting, Z.-H. Zhou, Isolation forest, in: Proc. 8th IEEE Int. Conf. Data Mining (ICDM), 2008, pp. 413–422.',
}
