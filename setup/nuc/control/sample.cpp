
#include <franka/robot.h>
#include <iostream>
int main(int argc, char** argv) {
    try {
        franka::Robot arm(argv[1], franka::RealtimeConfig::kIgnore);
        const auto s = arm.readOnce();
        std::cout.precision(12);
        if (s.robot_mode != franka::RobotMode::kIdle || static_cast<bool>(s.current_errors)) {
            std::cerr << s.robot_mode << " " << s.current_errors << std::endl;
            return 2;
        }
        for (double q : s.q) std::cout << q << " ";
        std::cout << "\nmode=" << s.robot_mode << " errors=" << s.current_errors;
        std::cout << "\nConfigured mass (kg): " << s.m_total << "\nConfigured CoM (m):";
        for (double v : s.F_x_Ctotal) std::cout << " " << v;
        std::cout << std::endl;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
