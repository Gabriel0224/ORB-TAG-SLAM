#ifndef ORB_WINDOW_SIM3_STABLE_MATH_H
#define ORB_WINDOW_SIM3_STABLE_MATH_H
#include "Thirdparty/g2o/g2o/types/sim3.h"
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ORB_SLAM3::WindowSim3Trial::V1Math {
template<class T> using Vec3=Eigen::Matrix<T,3,1>;
template<class T> using Vec7=Eigen::Matrix<T,7,1>;
template<class T> using Mat3=Eigen::Matrix<T,3,3>;

template<class T> Mat3<T> Hat(const Vec3<T>& x) {
    Mat3<T> a; a<<T(0),-x.z(),x.y(),x.z(),T(0),-x.x(),-x.y(),x.x(),T(0); return a;
}
template<class T> struct Pose {
    Eigen::Quaternion<T> q=Eigen::Quaternion<T>::Identity();
    Vec3<T> t=Vec3<T>::Zero(); T s=T(1);
    static Pose From(const g2o::Sim3& p) {
        Pose out; out.q=p.rotation().template cast<T>();
        out.t=p.translation().template cast<T>(); out.s=T(p.scale()); return out;
    }
    Pose inverse() const {
        Pose out; out.q=q.conjugate(); out.s=T(1)/s; out.t=out.q*((-out.s)*t); return out;
    }
    Pose operator*(const Pose& b) const {
        Pose out; out.q=q*b.q; out.t=s*(q*b.t)+t; out.s=s*b.s; return out;
    }
    Vec3<T> center() const { return q.conjugate()*((-T(1)/s)*t); }
};

// phi_1(A)=integral_0^1 exp(u*A)du. Scale first; no subtraction/division by sigma.
template<class T> Mat3<T> Phi1(const Mat3<T>& input) {
    const T norm=input.cwiseAbs().rowwise().sum().maxCoeff();
    int squares=0; T divisor=T(1);
    while(norm/divisor>T(0.5)) { ++squares; divisor*=T(2); if(squares>40) throw std::runtime_error("Reference matrix norm too large"); }
    const Mat3<T> a=input/divisor;
    Mat3<T> term=Mat3<T>::Identity(), w=term, exponential=term;
    for(int k=1;k<=100;++k) {
        term=(term*a/T(k)).eval(); exponential+=term; w+=term/T(k+1);
        if(term.cwiseAbs().maxCoeff()<std::numeric_limits<T>::epsilon()*T(0.125)) break;
        if(k==100) throw std::runtime_error("Reference series did not converge");
    }
    for(int k=0;k<squares;++k) {
        w=(T(0.5)*(Mat3<T>::Identity()+exponential)*w).eval();
        exponential=(exponential*exponential).eval();
    }
    return w;
}

template<class T> Pose<T> Exp(const Vec7<T>& u) {
    const Vec3<T> omega=u.template head<3>(); const T theta=omega.norm();
    Pose<T> out; out.s=std::exp(u[6]);
    if(theta>T(0)) {
        const T scale=std::sin(theta/T(2))/theta;
        out.q=Eigen::Quaternion<T>(std::cos(theta/T(2)),scale*omega.x(),scale*omega.y(),scale*omega.z());
    }
    const Mat3<T> a=Hat(omega)+u[6]*Mat3<T>::Identity();
    out.t=Phi1(a)*u.template segment<3>(3); return out;
}

template<class T> Vec3<T> RotationLog(Eigen::Quaternion<T> q) {
    q.normalize(); if(q.w()<T(0)) q.coeffs()*=T(-1);
    const T n=q.vec().norm();
    if(n==T(0)) return Vec3<T>::Zero();
    return (T(2)*std::atan2(n,q.w())/n)*q.vec();
}

template<class T> Vec7<T> Log(const Pose<T>& pose) {
    Vec7<T> out; out.template head<3>()=RotationLog(pose.q); out[6]=std::log(pose.s);
    const Mat3<T> a=Hat(Vec3<T>(out.template head<3>()))+out[6]*Mat3<T>::Identity();
    out.template segment<3>(3)=Phi1(a).partialPivLu().solve(pose.t); return out;
}

// Match the native Sim3 logarithm for small rotations and scales near one.
template<class T> Vec7<T> ApproxLog(const Pose<T>& pose) {
    Vec7<T> out; const T sigma=std::log(pose.s),eps=T(0.00001);
    const Mat3<T> r=pose.q.toRotationMatrix(),identity=Mat3<T>::Identity();
    const T d=T(0.5)*(r.trace()-T(1));
    Vec3<T> delta; delta<<r(2,1)-r(1,2),r(0,2)-r(2,0),r(1,0)-r(0,1);
    Vec3<T> omega; T a,b,c;
    if(std::abs(sigma)<eps) {
        c=T(1);
        if(d>T(1)-eps) { omega=T(0.5)*delta; a=T(0.5); b=T(1)/T(6); }
        else {
            const T theta=std::acos(d),theta2=theta*theta;
            omega=theta/(T(2)*std::sqrt(T(1)-d*d))*delta;
            a=(T(1)-std::cos(theta))/theta2; b=(theta-std::sin(theta))/(theta2*theta);
        }
    } else {
        c=(pose.s-T(1))/sigma;
        if(d>T(1)-eps) {
            const T sigma2=sigma*sigma; omega=T(0.5)*delta;
            a=((sigma-T(1))*pose.s+T(1))/sigma2;
            b=((T(0.5)*sigma2-sigma+T(1))*pose.s-T(1))/(sigma2*sigma);
        } else {
            const T theta=std::acos(d),theta2=theta*theta;
            omega=theta/(T(2)*std::sqrt(T(1)-d*d))*delta;
            const T x=pose.s*std::sin(theta),y=pose.s*std::cos(theta),z=theta2+sigma*sigma;
            a=(x*sigma+(T(1)-y)*theta)/(theta*z);
            b=(c-((y-T(1))*sigma+x*theta)/z)/theta2;
        }
    }
    const Mat3<T> o=Hat(omega),w=a*o+b*o*o+c*identity;
    out.template head<3>()=omega; out.template segment<3>(3)=w.partialPivLu().solve(pose.t); out[6]=sigma;
    return out;
}
}
#endif
