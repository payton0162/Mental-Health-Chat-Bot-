-- phpMyAdmin SQL Dump
-- version 5.2.1
-- https://www.phpmyadmin.net/
--
-- Host: localhost
-- Generation Time: Sep 30, 2025 at 09:04 PM
-- Server version: 10.4.28-MariaDB
-- PHP Version: 8.2.4

SET SQL_MODE = "NO_AUTO_VALUE_ON_ZERO";
START TRANSACTION;
SET time_zone = "+00:00";


/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!40101 SET NAMES utf8mb4 */;

--
-- Database: `mental_health_apps_features`
--

-- --------------------------------------------------------

--
-- Table structure for table `feature_list`
--

CREATE TABLE `feature_list` (
  `feature_ids` varchar(11) DEFAULT NULL,
  `feature_name` varchar(255) DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8 COLLATE=utf8_general_ci;

--
-- Dumping data for table `feature_list`
--

INSERT INTO `feature_list` (`feature_ids`, `feature_name`) VALUES
('FT1', 'Mood Tracking (chart, calendar, timeline, check-ins)'),
('FT2', 'Mental Health Plan'),
('FT3', 'Breathing Exercises'),
('FT4', 'Guided Exercises'),
('FT5', 'Mental Health Testing'),
('FT6', 'Meditation'),
('FT7', 'Journaling (mood, gratitude, reflection)'),
('FT8', 'Cognitive Reframing'),
('FT9', 'Goal Setting'),
('FT10', 'AI Insights'),
('FT11', 'Community Support (groups, live chat, coaching, forums)'),
('FT12', 'Access to Mental Health Resources (articles, videos)'),
('FT13', 'Inspiring Quotes'),
('FT14', 'Interactive Tools'),
('FT15', 'Physical Exercises'),
('FT16', 'Soundscapes/ASMR Sounds'),
('FT17', 'First Aid Exercises'),
('FT18', 'Music Radio'),
('FT19', 'Sleep Reminder'),
('FT20', 'Self-help Courses'),
('FT21', 'Real-life Appointments for Mental Health'),
('FT22', 'Guided AI Chat'),
('FT23', 'Unguided AI Chat'),
('FT24', 'Other Languages Available'),
('FT25', 'Game Feature');
COMMIT;

/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
